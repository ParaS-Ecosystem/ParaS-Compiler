/**
 * Copyright (c) 2026 Centre for Development of Advanced Computing (C-DAC)
 *
 * This file is part of the ParaS Compiler, a component of the ParaS Ecosystem.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __PARAS_GPU_RUNTIME_API_HPP__
#define __PARAS_GPU_RUNTIME_API_HPP__

#include "kem_gpu/gpu_utilities.hpp"

#if PARAS_HIP_BACKEND

#include <hip/hip_runtime.h>

#define commonError_t hipError_t
#define commonStream_t hipStream_t
#define commonEvent_t hipEvent_t
#define commonDeviceProp hipDeviceProp_t
#define commonPointerAttributes hipPointerAttribute_t
#define commonMemoryType hipMemoryType
#define commonSuccess hipSuccess
#define commonStreamNonBlocking hipStreamNonBlocking
#define commonEventDisableTiming hipEventDisableTiming
#define commonErrorNotReady hipErrorNotReady
#define commonMemcpyDefault hipMemcpyDefault
#define commonMemoryTypeHost hipMemoryTypeHost
#define commonMemoryTypeDevice hipMemoryTypeDevice
#define commonMemoryTypeManaged hipMemoryTypeManaged
#define commonGetErrorString hipGetErrorString
#define commonGetLastError hipGetLastError
#define commonSetDevice hipSetDevice
#define commonGetDevice hipGetDevice
#define commonGetDeviceProperties hipGetDeviceProperties
#define commonDeviceSynchronize hipDeviceSynchronize
#define commonStreamCreateWithFlags hipStreamCreateWithFlags
#define commonStreamSynchronize hipStreamSynchronize
#define commonStreamDestroy hipStreamDestroy
#define commonStreamQuery hipStreamQuery
#define commonStreamWaitEvent hipStreamWaitEvent
#define commonEventCreateWithFlags hipEventCreateWithFlags
#define commonEventRecord hipEventRecord
#define commonEventSynchronize hipEventSynchronize
#define commonEventQuery hipEventQuery
#define commonEventDestroy hipEventDestroy
#define commonMalloc hipMalloc
#define commonMallocManaged hipMallocManaged
#define commonMallocHost hipHostMalloc
#define commonFree hipFree
#define commonFreeHost hipHostFree
#define commonMemcpyAsync hipMemcpyAsync
#define commonMemcpy hipMemcpy
#define commonMemsetAsync hipMemsetAsync
#define commonMemcpyToSymbolAsync hipMemcpyToSymbolAsync
#define commonMemcpyHostToDevice hipMemcpyHostToDevice
#define PARAS_GPU_SYMBOL(x) HIP_SYMBOL(x)
#define commonPointerGetAttributes hipPointerGetAttributes
#ifndef CUDART_VERSION
#define CUDART_VERSION 12000
#endif

#elif PARAS_CUDA_BACKEND
#define PARAS_GPU_SYMBOL(x) x
#include <cuda_runtime.h>
#define commonError_t cudaError_t
#define commonStream_t cudaStream_t
#define commonEvent_t cudaEvent_t
#define commonDeviceProp cudaDeviceProp
#define commonPointerAttributes cudaPointerAttributes
#define commonMemoryType cudaMemoryType
#define commonSuccess cudaSuccess
#define commonStreamNonBlocking cudaStreamNonBlocking
#define commonEventDisableTiming cudaEventDisableTiming
#define commonErrorNotReady cudaErrorNotReady
#define commonMemcpyDefault cudaMemcpyDefault
#define commonMemoryTypeHost cudaMemoryTypeHost
#define commonMemoryTypeDevice cudaMemoryTypeDevice
#define commonMemoryTypeManaged cudaMemoryTypeManaged
#define commonGetErrorString cudaGetErrorString
#define commonGetLastError cudaGetLastError
#define commonSetDevice cudaSetDevice
#define commonGetDevice cudaGetDevice
#define commonGetDeviceProperties cudaGetDeviceProperties
#define commonDeviceSynchronize cudaDeviceSynchronize
#define commonStreamCreateWithFlags cudaStreamCreateWithFlags
#define commonStreamSynchronize cudaStreamSynchronize
#define commonStreamDestroy cudaStreamDestroy
#define commonStreamQuery cudaStreamQuery
#define commonStreamWaitEvent cudaStreamWaitEvent
#define commonEventCreateWithFlags cudaEventCreateWithFlags
#define commonEventRecord cudaEventRecord
#define commonEventSynchronize cudaEventSynchronize
#define commonEventQuery cudaEventQuery
#define commonEventDestroy cudaEventDestroy
#define commonMalloc cudaMalloc
#define commonMallocManaged cudaMallocManaged
#define commonMallocHost cudaMallocHost
#define commonFree cudaFree
#define commonFreeHost cudaFreeHost
#define commonMemcpyAsync cudaMemcpyAsync
#define commonMemcpy cudaMemcpy
#define commonMemsetAsync cudaMemsetAsync
#define commonMemcpyToSymbolAsync cudaMemcpyToSymbolAsync
#define commonMemcpyHostToDevice cudaMemcpyHostToDevice
#define PARAS_GPU_SYMBOL(x) x
#define commonPointerGetAttributes cudaPointerGetAttributes
#ifndef CUDART_VERSION
#define CUDART_VERSION 12000
#endif
#endif

#endif
