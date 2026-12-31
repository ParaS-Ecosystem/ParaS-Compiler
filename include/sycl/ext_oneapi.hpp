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

#ifndef __PARAS_EXT_ONEAPI_HPP__
#define __PARAS_EXT_ONEAPI_HPP__

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "kem_gpu/gpu_utilities.hpp"
#include "multi_ptr.hpp"
#include "nd_item.hpp"
#include "sub_group.hpp"

namespace sycl {
namespace ext {
namespace oneapi {

class sub_group_mask {
  std::uint64_t bits_ = 0;
  std::uint32_t size_ = 0;

public:
  PARAS_KERNEL_HD sub_group_mask() = default;
  PARAS_KERNEL_HD sub_group_mask(std::uint64_t bits, std::uint32_t size)
      : bits_(size >= 64 ? bits : bits & ((std::uint64_t(1) << size) - 1)),
        size_(size) {}

  PARAS_KERNEL_HD bool test(id<1> i) const { return (bits_ >> i[0]) & 1u; }
  PARAS_KERNEL_HD bool operator[](id<1> i) const { return test(i); }
  PARAS_KERNEL_HD bool all() const { return count() == size_; }
  PARAS_KERNEL_HD bool any() const { return bits_ != 0; }
  PARAS_KERNEL_HD bool none() const { return bits_ == 0; }
  PARAS_KERNEL_HD std::uint32_t count() const {
    std::uint32_t c = 0;
    for (std::uint64_t b = bits_; b; b &= b - 1)
      ++c;
    return c;
  }
  PARAS_KERNEL_HD std::uint32_t size() const { return size_; }
  PARAS_KERNEL_HD id<1> find_low() const {
    for (std::uint32_t i = 0; i < size_; ++i)
      if ((bits_ >> i) & 1u)
        return id<1>(i);
    return id<1>(size_);
  }
  PARAS_KERNEL_HD id<1> find_high() const {
    for (std::uint32_t i = size_; i-- > 0;)
      if ((bits_ >> i) & 1u)
        return id<1>(i);
    return id<1>(size_);
  }
  PARAS_KERNEL_HD void set() {
    *this = sub_group_mask(~std::uint64_t(0), size_);
  }
  PARAS_KERNEL_HD void set(id<1> i, bool v = true) {
    if (v)
      bits_ |= std::uint64_t(1) << i[0];
    else
      bits_ &= ~(std::uint64_t(1) << i[0]);
  }
  PARAS_KERNEL_HD void reset() { bits_ = 0; }
  PARAS_KERNEL_HD void reset(id<1> i) { set(i, false); }
  PARAS_KERNEL_HD void flip() { *this = sub_group_mask(~bits_, size_); }
  PARAS_KERNEL_HD void flip(id<1> i) { bits_ ^= std::uint64_t(1) << i[0]; }
  template <typename T>
  PARAS_KERNEL_HD void extract_bits(T &out, id<1> pos = 0) const {
    out = static_cast<T>(bits_ >> pos[0]);
  }
  template <typename T>
  PARAS_KERNEL_HD void insert_bits(const T &in, id<1> pos = 0) {
    *this = sub_group_mask(bits_ | (static_cast<std::uint64_t>(in) << pos[0]),
                           size_);
  }

  PARAS_KERNEL_HD friend bool operator==(const sub_group_mask &a,
                                         const sub_group_mask &b) {
    return a.bits_ == b.bits_ && a.size_ == b.size_;
  }
  PARAS_KERNEL_HD friend bool operator!=(const sub_group_mask &a,
                                         const sub_group_mask &b) {
    return !(a == b);
  }
  PARAS_KERNEL_HD sub_group_mask operator~() const {
    return sub_group_mask(~bits_, size_);
  }
  PARAS_KERNEL_HD friend sub_group_mask operator&(sub_group_mask a,
                                                  const sub_group_mask &b) {
    return sub_group_mask(a.bits_ & b.bits_, a.size_);
  }
  PARAS_KERNEL_HD friend sub_group_mask operator|(sub_group_mask a,
                                                  const sub_group_mask &b) {
    return sub_group_mask(a.bits_ | b.bits_, a.size_);
  }
  PARAS_KERNEL_HD friend sub_group_mask operator^(sub_group_mask a,
                                                  const sub_group_mask &b) {
    return sub_group_mask(a.bits_ ^ b.bits_, a.size_);
  }
  PARAS_KERNEL_HD sub_group_mask &operator&=(const sub_group_mask &o) {
    return *this = *this & o;
  }
  PARAS_KERNEL_HD sub_group_mask &operator|=(const sub_group_mask &o) {
    return *this = *this | o;
  }
  PARAS_KERNEL_HD sub_group_mask &operator^=(const sub_group_mask &o) {
    return *this = *this ^ o;
  }
};

template <typename Group>
PARAS_KERNEL_HD sub_group_mask group_ballot(Group g, bool predicate = true) {
  const std::uint32_t n =
      static_cast<std::uint32_t>(g.get_local_linear_range());
#if defined(__CUDA_ARCH__) ||                                                  \
    (defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_NVIDIA__))
  return sub_group_mask(
      __ballot_sync(static_cast<unsigned>(paras_sub_group_mask()), predicate),
      n);
#elif defined(__AMDGCN__)
#if PARAS_AMDGCN_WAVE_SIZE == 32
  return sub_group_mask(__builtin_amdgcn_ballot_w32(predicate), n);
#else
  return sub_group_mask(__builtin_amdgcn_ballot_w64(predicate), n);
#endif
#else
  return sub_group_mask(predicate ? 1u : 0u, n);
#endif
}

template <typename T, typename Group>
PARAS_KERNEL_HD
    multi_ptr<T, access::address_space::local_space, access::decorated::legacy>
    group_local_memory_for_overwrite(Group) {
#if PARAS_DEVICE_PASS
  alignas(T) __shared__ unsigned char storage[sizeof(T)];
  return multi_ptr<T, access::address_space::local_space,
                   access::decorated::legacy>(reinterpret_cast<T *>(storage));
#elif !PARAS_GPU_BACKEND
  static_assert(
      sizeof(T) <= paras_host_detail::kHostLocalMemBytes / 2,
      "group_local_memory_for_overwrite: type too large for the host");
  unsigned char *base = paras_host_detail::tl_group_scratch;
  if (base == nullptr) {
    alignas(64) static thread_local unsigned char
        own[paras_host_detail::kHostLocalMemBytes / 2];
    return multi_ptr<T, access::address_space::local_space,
                     access::decorated::legacy>(reinterpret_cast<T *>(own));
  }
  return multi_ptr<T, access::address_space::local_space,
                   access::decorated::legacy>(
      reinterpret_cast<T *>(base + paras_host_detail::kHostLocalMemBytes / 2));
#else
  return multi_ptr<T, access::address_space::local_space,
                   access::decorated::legacy>(nullptr);
#endif
}

namespace this_work_item {
PARAS_KERNEL_HD inline sub_group get_sub_group() { return sub_group(); }

template <int Dims> PARAS_KERNEL_HD nd_item<Dims> get_nd_item() {
  id<Dims> g, l, grp;
  range<Dims> gr, lr, grr;
#if PARAS_DEVICE_PASS

  const unsigned t[3] = {threadIdx.x, threadIdx.y, threadIdx.z};
  const unsigned b[3] = {blockIdx.x, blockIdx.y, blockIdx.z};
  const unsigned bd[3] = {blockDim.x, blockDim.y, blockDim.z};
  const unsigned gd[3] = {gridDim.x, gridDim.y, gridDim.z};
  for (int d = 0; d < Dims; ++d) {
    const int hw = Dims - 1 - d;
    l[d] = t[hw];
    grp[d] = b[hw];
    lr[d] = bd[hw];
    grr[d] = gd[hw];
    gr[d] = static_cast<std::size_t>(bd[hw]) * gd[hw];
    g[d] = static_cast<std::size_t>(b[hw]) * bd[hw] + t[hw];
  }
#elif !PARAS_GPU_BACKEND
  const paras_host_detail::host_nd_info &nd = paras_host_detail::tl_nd_info;
  std::size_t lin = paras_host_detail::tl_local_linear_id,
              glin = nd.group_linear;
  for (int d = Dims - 1; d >= 0; --d) {
    const int s = nd.dims - Dims + d;
    const std::size_t L = s >= 0 ? nd.local[s] : 1,
                      G = s >= 0 ? nd.groups[s] : 1;
    lr[d] = L;
    grr[d] = G;
    gr[d] = L * G;
    l[d] = lin % L;
    lin /= L;
    grp[d] = glin % G;
    glin /= G;
    g[d] = grp[d] * L + l[d];
  }
#endif
  return nd_item<Dims>(g, l, grp, gr, lr, grr);
}
} // namespace this_work_item

namespace experimental {
template <typename... Args>
PARAS_KERNEL_HD int printf(const char *format, Args... args) {
  return ::printf(format, args...);
}
PARAS_KERNEL_HD inline sub_group this_sub_group() {
  return this_work_item::get_sub_group();
}
template <int Dims> PARAS_KERNEL_HD nd_item<Dims> this_nd_item() {
  return this_work_item::get_nd_item<Dims>();
}
} // namespace experimental

} // namespace oneapi
} // namespace ext
} // namespace sycl

#endif
