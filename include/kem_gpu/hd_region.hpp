/**
 * Copyright (c) 2026 Centre for Development of Advanced Computing (C-DAC)
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __PARAS_HD_REGION_HPP__
#define __PARAS_HD_REGION_HPP__

#if defined(__HIP__) || defined(__CUDA__)
#include "kem_gpu/hd_region_std.hpp"
#define PARAS_HD_PRAGMA_(x) _Pragma(#x)
#define PARAS_HD_REGION_OPEN                                                   \
  PARAS_HD_PRAGMA_(clang force_cuda_host_device begin)
#define PARAS_HD_REGION_CLOSE                                                  \
  PARAS_HD_PRAGMA_(clang force_cuda_host_device end)
#define PARAS_HD_REGION_PAUSE                                                  \
  PARAS_HD_PRAGMA_(clang force_cuda_host_device end)
#define PARAS_HD_REGION_RESUME                                                 \
  PARAS_HD_PRAGMA_(clang force_cuda_host_device begin)
#else
#define PARAS_HD_REGION_OPEN
#define PARAS_HD_REGION_CLOSE
#define PARAS_HD_REGION_PAUSE
#define PARAS_HD_REGION_RESUME
#endif

#endif
