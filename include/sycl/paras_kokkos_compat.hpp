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

#ifndef __PARAS_KOKKOS_COMPAT_HPP__
#define __PARAS_KOKKOS_COMPAT_HPP__

#if !defined(__CUDA__) && !defined(__HIP__) &&                                 \
    !defined(KOKKOS_IF_ON_DEVICE) && !defined(KOKKOS_IF_ON_HOST)

#include "../kem/host_pool.hpp"

namespace paras_host_detail {
inline bool kokkos_on_device() noexcept { return tl_in_host_pool; }
} // namespace paras_host_detail

#define KOKKOS_IF_ON_DEVICE(CODE)                                              \
  if (!__builtin_is_constant_evaluated() &&                                    \
      ::paras_host_detail::kokkos_on_device()) {                               \
    KOKKOS_IMPL_STRIP_PARENS(CODE)                                             \
  }
#define KOKKOS_IF_ON_HOST(CODE)                                                \
  if (__builtin_is_constant_evaluated() ||                                     \
      !::paras_host_detail::kokkos_on_device()) {                              \
    KOKKOS_IMPL_STRIP_PARENS(CODE)                                             \
  }

#endif

#endif
