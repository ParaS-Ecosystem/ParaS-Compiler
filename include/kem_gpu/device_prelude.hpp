/**
 * Copyright (c) 2026 Centre for Development of Advanced Computing (C-DAC)
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __PARAS_DEVICE_PRELUDE_HPP__
#define __PARAS_DEVICE_PRELUDE_HPP__

#if (defined(__HIP__) || defined(__CUDA__)) && defined(__cplusplus)
#include <cstddef>
#if defined(__GLIBCXX__) &&                                                    \
    (defined(_GLIBCXX_ASSERTIONS) || defined(_GLIBCXX_PARALLEL) ||             \
     defined(_GLIBCXX_PARALLEL_ASSERTIONS))
namespace std {
__attribute__((device)) __attribute__((noreturn)) inline void
__glibcxx_assert_fail(const char *, int, const char *, const char *) noexcept {
  __builtin_trap();
}
__attribute__((device)) __attribute__((noreturn)) inline void
__glibcxx_assert_fail() noexcept {
  __builtin_trap();
}
}
#endif

#endif

#endif
