/**
 * Copyright (c) 2026 Centre for Development of Advanced Computing (C-DAC)
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __PARAS_DEVICE_PRELUDE_HPP__
#define __PARAS_DEVICE_PRELUDE_HPP__

#if (defined(__HIP__) || defined(__CUDA__)) && defined(__cplusplus)
#include <cstddef>
#if defined(__CUDA__) && !defined(__HIP__) && __clang_major__ >= 21
#define PARAS_CLANG_HAS_GLIBCXX_ASSERT_WRAPPER 1
#endif
#if defined(__GLIBCXX__) && !defined(__CLANG_CUDA_WRAPPERS_BITS_CPP_CONFIG) && \
    !defined(PARAS_CLANG_HAS_GLIBCXX_ASSERT_WRAPPER)
namespace std {
__attribute__((device)) __attribute__((noreturn)) inline void
__glibcxx_assert_fail(const char *, int, const char *, const char *) noexcept {
  __builtin_trap();
}
__attribute__((device)) inline void __glibcxx_assert_fail() noexcept {}
} // namespace std
#endif

#endif

#endif
