/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCOMM_EXPERIMENTAL_ROOT_SLOT_H
#define HCOMM_EXPERIMENTAL_ROOT_SLOT_H

#include <functional>
#include <memory>
#include <new>
#include <mutex>
#include <string>
#include <utility>
#include <hccl/hccl_types.h>
#include <securec.h>

namespace hcomm_snapshot {
// A slot owns storage, never the communicator. During normal execution only
// live HCOMM shared_ptrs own this slot. During sleep the coordinator holds it.
struct RootSlot {
    std::string name;
    std::string key;
    uint32_t size;
    uint32_t rank;
    HcclComm address;
    std::weak_ptr<void> live;
    std::shared_ptr<void> graph;
    std::function<HcclResult()> reconnect;
    HcclResult graphStatus = HCCL_SUCCESS;
    std::function<HcclResult(const HcclRootInfo&, HcclComm*)> rebuild;
};

bool Enabled();
std::shared_ptr<RootSlot> ClosingSlot();
std::shared_ptr<void> CreateGraphState();
std::pair<std::unique_lock<std::mutex>, bool> AcquireQueryGuard();
bool Register(const std::shared_ptr<RootSlot>& slot);
std::shared_ptr<RootSlot> RestoringSlot();

template <class T>
struct Storage final : RootSlot {
    alignas(T) unsigned char bytes[sizeof(T)];
};

template <class T, class Root, class Config, class Init>
std::shared_ptr<T> MakeRoot(
    uint32_t size, uint32_t rank, const Root& root, const Config& config, bool scalable, Init init)
{
    const auto bytes = config.GetConfigBufferSize();
    const auto& name = config.GetConfigCommName();
    if (!Enabled()) {
        return std::make_shared<T>(bytes, bytes, name, config.GetConfigBufferName());
    }
    if (scalable || size == 0 || rank >= size) {
        return {};
    }
    auto slot = std::static_pointer_cast<Storage<T>>(RestoringSlot());
    const bool rebind = (slot != nullptr);
    if (rebind) {
        if (slot->size != size || slot->rank != rank || slot->name != name || !slot->live.expired()) {
            return {};
        }
    } else {
        slot = std::make_shared<Storage<T>>();
        slot->size = size;
        slot->rank = rank;
        slot->name = name;
        slot->key = root.identifier;
        slot->rebuild = [init, size, rank, config](const HcclRootInfo& info, HcclComm* out) {
            Root next{};
            static_assert(sizeof(next) <= sizeof(info.internal), "unsupported root handle");
            if (memcpy_s(&next, sizeof(next), info.internal, sizeof(next)) != EOK) {
                return HCCL_E_MEMORY;
            }
            return init(size, rank, next, config, out, false);
        };
    }
    T* raw = new (slot->bytes) T(bytes, bytes, name, config.GetConfigBufferName());
    auto comm = std::shared_ptr<T>(raw, [slot](T* value) mutable {
        value->~T();
        // Do not keep the slot alive through the weak_ptr control block.
        slot.reset();
    });
    slot->address = raw;
    slot->live = comm;
    if (!rebind && !Register(slot)) {
        return {};
    }
    return comm;
}
} // namespace hcomm_snapshot

// Single-device experiment. Caller must quiesce all producers and consumers,
// except HcclGetCommAsyncError, until restore has succeeded.
using HcommExchangeRoot = int (*)(const char*, uint32_t, uint32_t, void*, uint32_t, void*);
extern "C" {
HcclResult HcommSnapshotEnable();
HcclResult HcommSnapshotDetach(uint32_t* count);
HcclResult HcommSnapshotRestore(HcommExchangeRoot exchange, void* context);
}
#endif
