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

#ifndef __PARAS_SYCL_HPP__
#define __PARAS_SYCL_HPP__

#ifndef SYCL_LANGUAGE_VERSION
#define SYCL_LANGUAGE_VERSION 202012L

#include <assert.h>
#endif

#include "kem_gpu/hd_region.hpp"
#ifndef PARAS_HD_REGION_ACTIVE
#define PARAS_HD_REGION_ACTIVE
#define PARAS_HD_REGION_OWNER_SYCL_HPP
PARAS_HD_REGION_OPEN
#endif

#include "access.hpp"
#include "accessor.hpp"
#include "aspect.hpp"
#include "atomic_ref.hpp"
#if PARAS_BUFFERS_ENABLED
#include "buffer.hpp"
#else
#include "no_buffers.hpp"
#endif
#include "context.hpp"
#include "data_types.hpp"
#include "marray.hpp"
#include "marray_vec_logical_ops.hpp"
#include "detail.hpp"
#include "device.hpp"
#include "device_selector.hpp"
#include "event.hpp"
#include "exception.hpp"
#include "get_pointer_type.hpp"
#include "global_ptr.hpp"
#include "group.hpp"
#include "h_item.hpp"
#include "kernel_handler.hpp"
#include "device_copyable.hpp"
#include "private_memory.hpp"
#include "group_algorithms.hpp"
#include "group_barrier.hpp"
#include "handler.hpp"
#include "id.hpp"
#include "info.hpp"
#include "kernel.hpp"
#include "interop_handle.hpp"
#include "item.hpp"
#include "local_ptr.hpp"
#include "math.hpp"
#include "math_builtins_extra.hpp"
#include "multi_ptr.hpp"
#include "decorated_ptr_and_device_event.hpp"
#include "atomic.hpp"
#include "constant_ptr.hpp"
#include "host_ptr.hpp"
#include "native.hpp"
#include "nd_item.hpp"
#include "nd_range.hpp"
#include "stream.hpp"
#include "image.hpp"
#include "private_ptr.hpp"
#include "property_list.hpp"
#include "queue.hpp"
#include "range.hpp"
#include "sub_group.hpp"
#include "usm.hpp"
#include "usm_alloc.hpp"
#include "ext_oneapi.hpp"

#if !defined(__CUDA__) && !defined(__HIP__)
#include <cassert>
#endif

#ifdef PARAS_HD_REGION_OWNER_SYCL_HPP
PARAS_HD_REGION_CLOSE
#undef PARAS_HD_REGION_OWNER_SYCL_HPP
#undef PARAS_HD_REGION_ACTIVE
#endif

#endif
