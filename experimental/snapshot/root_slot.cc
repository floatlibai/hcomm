/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "root_slot.h"
#include <algorithm>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <hccl/hccl_comm.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace hcomm_snapshot {
namespace {
enum class Phase { OFF, READY, CLOSING, ASLEEP, OPENING, FAILED };

struct Registry {
    std::mutex mutex;
    std::condition_variable ready;
    std::atomic<Phase> phase{Phase::OFF};
    std::vector<std::weak_ptr<RootSlot>> known;
    std::vector<std::shared_ptr<RootSlot>> saved;
};

Registry& GetRegistry()
{
    static Registry registry;
    return registry;
}

thread_local std::shared_ptr<RootSlot> target;
thread_local std::shared_ptr<RootSlot> closing;

void Publish(Phase phase)
{
    auto& reg = GetRegistry();
    {
        std::lock_guard<std::mutex> lock(reg.mutex);
        reg.phase.store(phase);
    }
    reg.ready.notify_all();
}

HcclResult Reopen(const std::shared_ptr<RootSlot>& slot, HcommExchangeRoot exchange, void* context)
{
    HcclRootInfo info{};
    if (slot->rank == 0) {
        auto ret = HcclGetRootInfo(&info);
        if (ret != HCCL_SUCCESS) {
            return ret;
        }
    }
    if (exchange(slot->key.c_str(), slot->rank, slot->size, &info, sizeof(info), context) != 0) {
        return HCCL_E_UNAVAIL;
    }
    HcclComm restored = nullptr;
    target = slot;
    auto ret = slot->rebuild(info, &restored);
    target.reset();
    if (ret != HCCL_SUCCESS) {
        return ret;
    }
    if (restored != slot->address || slot->live.expired()) {
        return HCCL_E_INTERNAL;
    }
    auto reconnect = std::move(slot->reconnect);
    slot->reconnect = nullptr;
    return reconnect ? reconnect() : HCCL_SUCCESS;
}
} // namespace

std::shared_ptr<RootSlot> ClosingSlot()
{
    return closing;
}

bool Enabled()
{
    return GetRegistry().phase.load() != Phase::OFF;
}

std::shared_ptr<RootSlot> RestoringSlot()
{
    return target;
}

// A framework watchdog may poll throughout sleep. Never dereference the slot
// between generations and never fabricate a successful device query.
std::pair<std::unique_lock<std::mutex>, bool> AcquireQueryGuard()
{
    auto& reg = GetRegistry();
    std::unique_lock<std::mutex> lock(reg.mutex, std::defer_lock);
    if (!Enabled()) {
        return {std::move(lock), true};
    }
    lock.lock();
    reg.ready.wait(lock, [&reg] {
        const auto phase = reg.phase.load();
        return phase == Phase::READY || phase == Phase::FAILED;
    });
    return {std::move(lock), reg.phase.load() == Phase::READY};
}

bool Register(const std::shared_ptr<RootSlot>& slot)
{
    auto& reg = GetRegistry();
    std::lock_guard<std::mutex> lock(reg.mutex);
    if (reg.phase.load() != Phase::READY) {
        return false;
    }
    auto& known = reg.known;
    known.erase(std::remove_if(known.begin(), known.end(), [](const auto& ptr) { return ptr.expired(); }), known.end());
    known.emplace_back(slot);
    return true;
}

HcclResult Detach(uint32_t* count)
{
    auto& reg = GetRegistry();
    {
        std::lock_guard<std::mutex> lock(reg.mutex);
        if (reg.phase.load() != Phase::READY) {
            return HCCL_E_UNAVAIL;
        }
        reg.phase.store(Phase::CLOSING);
        for (const auto& ref : reg.known) {
            auto slot = ref.lock();
            if (slot != nullptr && !slot->live.expired()) {
                reg.saved.emplace_back(std::move(slot));
            }
        }
    }
    // Common global order prevents cycles for overlapping subgroups.
    std::sort(reg.saved.begin(), reg.saved.end(), [](const auto& a, const auto& b) { return a->key < b->key; });
    for (size_t i = 0; i < reg.saved.size(); ++i) {
        const auto& slot = reg.saved[i];
        if (slot->key.empty() || (i > 0 && reg.saved[i - 1]->key == slot->key)) {
            reg.saved.clear();
            Publish(Phase::READY);
            return HCCL_E_NOT_SUPPORT;
        }
    }
    for (const auto& slot : reg.saved) {
        slot->graph = CreateGraphState();
        closing = slot;
        auto ret = HcclCommDestroy(slot->address);
        closing.reset();
        if (ret == HCCL_SUCCESS) {
            ret = slot->graphStatus;
        }
        if (ret != HCCL_SUCCESS || !slot->live.expired()) {
            Publish(Phase::FAILED);
            return ret == HCCL_SUCCESS ? HCCL_E_AGAIN : ret;
        }
    }
    *count = static_cast<uint32_t>(reg.saved.size());
    reg.phase.store(Phase::ASLEEP);
    return HCCL_SUCCESS;
}
} // namespace hcomm_snapshot

extern "C" __attribute__((visibility("default"))) HcclResult HcommSnapshotEnable()
{
    using namespace hcomm_snapshot;
    auto expected = Phase::OFF;
    return GetRegistry().phase.compare_exchange_strong(expected, Phase::READY) ? HCCL_SUCCESS : HCCL_E_UNAVAIL;
}

extern "C" __attribute__((visibility("default"))) HcclResult HcommSnapshotDetach(uint32_t* count)
{
    using namespace hcomm_snapshot;
    if (count == nullptr) {
        return HCCL_E_PARA;
    }
    try {
        return Detach(count);
    } catch (...) {
        closing.reset();
        Publish(Phase::FAILED);
        return HCCL_E_INTERNAL;
    }
}

extern "C" __attribute__((visibility("default"))) HcclResult HcommSnapshotRestore(
    HcommExchangeRoot exchange, void* context)
{
    using namespace hcomm_snapshot;
    if (exchange == nullptr) {
        return HCCL_E_PARA;
    }
    auto& reg = GetRegistry();
    auto expected = Phase::ASLEEP;
    if (!reg.phase.compare_exchange_strong(expected, Phase::OPENING)) {
        return HCCL_E_UNAVAIL;
    }
    try {
        for (const auto& slot : reg.saved) {
            auto ret = Reopen(slot, exchange, context);
            if (ret != HCCL_SUCCESS) {
                Publish(Phase::FAILED);
                return ret;
            }
        }
        reg.saved.clear();
#if defined(__GLIBC__)
        // Reconnect creates and retires large temporary buffers on different
        // transport threads. Trim idle arenas once per process while callers
        // are still quiescent. This affects the entire process, only when
        // the application has explicitly enabled the snapshot extension.
        (void)malloc_trim(0);
#endif
        Publish(Phase::READY);
        return HCCL_SUCCESS;
    } catch (...) {
        target.reset();
        Publish(Phase::FAILED);
        return HCCL_E_INTERNAL;
    }
}

extern "C" __attribute__((visibility("default"))) bool HcommSnapshotEnabled()
{
    return hcomm_snapshot::Enabled();
}
