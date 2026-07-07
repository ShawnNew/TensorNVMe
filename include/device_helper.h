#pragma once

// Centralizes device (CUDA / MLU) includes and the shared GPU->CPU (h2d)
// predicates used by all three IO backends' write_tensor(). Only the pthread
// backend adds stream guards (see pthread_backend.cpp); aio/uring use the
// synchronous to_cpu_sync() here.
//
// Device support is compiled in/out via DISABLE_CUDA / DISABLE_MLU, mirroring
// the existing DISABLE_URING / DISABLE_AIO / DISABLE_PTHREAD pattern. By
// default CUDA is enabled (c10/cuda ships with stock torch) and MLU is disabled
// (c10/mlu-style headers only exist when torch_mlu is installed). setup.py
// auto-detects torch_mlu + NEUWARE_HOME and turns MLU on.

#include <torch/torch.h>
#include <optional>

#ifndef DISABLE_CUDA
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#endif

#ifndef DISABLE_MLU
// MLU headers ship under torch_mlu/csrc/include/ (resolved relative to that
// include root added by setup.py). cnrt.h comes from $NEUWARE_HOME/include.
#include "framework/core/MLUStream.h"
#include "framework/core/stream_guard.h"
#include "framework/core/mlu_guard.h"
#endif

// True if the tensor lives on any enabled accelerator (CUDA and/or MLU).
// CUDA is detected with c10::Device::is_cuda(). MLU is registered by torch_mlu
// as the PrivateUse1 backend, so it is detected with the same predicate
// torch_mlu's own C++ code uses: device().type() == at::kPrivateUse1
// (see torch_mlu/csrc/include/aten/utils/utils.h). This avoids relying on
// is_mlu() being exposed as a C++ method (it is a Python-side property only).
inline bool is_device_tensor(const torch::Tensor &t)
{
    bool r = false;
#ifndef DISABLE_CUDA
    r = r || t.device().is_cuda();
#endif
#ifndef DISABLE_MLU
    r = r || t.device().type() == at::kPrivateUse1;
#endif
    return r;
}

// True iff the tensor is on MLU (PrivateUse1). Used to branch stream capture.
inline bool is_mlu_tensor(const torch::Tensor &t)
{
#ifndef DISABLE_MLU
    return t.device().type() == at::kPrivateUse1;
#else
    (void)t;
    return false;
#endif
}

inline bool is_cuda_tensor(const torch::Tensor &t)
{
#ifndef DISABLE_CUDA
    return t.device().is_cuda();
#else
    (void)t;
    return false;
#endif
}

// Synchronous GPU->CPU copy used by aio/uring write_tensor() and as the body
// of pthread's stream-guarded branch. Dispatches through ATen, so it works for
// both CUDA and MLU (torch_mlu registers the MLU kernels) without any direct
// cnrt call. `pinned` (if provided) is the destination pinned-CPU tensor.
inline torch::Tensor to_cpu_sync(const torch::Tensor &t, std::optional<torch::Tensor> pinned)
{
    if (pinned.has_value())
    {
        pinned.value().copy_(t, /*non_blocking=*/false);
        return pinned.value();
    }
    return t.to(t.options().device(c10::DeviceType::CPU), /*non_blocking=*/false, /*copy=*/false);
}
