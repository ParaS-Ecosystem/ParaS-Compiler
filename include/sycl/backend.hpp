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

#ifndef __PARAS_BACKEND_HPP__
#define __PARAS_BACKEND_HPP__

namespace sycl {

enum class backend {
  cuda,
  host,
  hip,

  ext_oneapi_cuda = cuda,
  ext_oneapi_hip = hip,
  ext_oneapi_level_zero
};

template <typename Stream>
inline auto operator<<(Stream &os, backend b) -> decltype(os << "") {
  switch (b) {
  case backend::cuda:
    return os << "ext_oneapi_cuda";
  case backend::hip:
    return os << "ext_oneapi_hip";
  case backend::host:
    return os << "host";
  case backend::ext_oneapi_level_zero:
    return os << "ext_oneapi_level_zero";
  }
  return os << "unknown";
}
} // namespace sycl

#endif
