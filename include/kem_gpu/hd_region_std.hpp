/**
 * Copyright (c) 2026 Centre for Development of Advanced Computing (C-DAC)
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __PARAS_HD_REGION_STD_HPP__
#define __PARAS_HD_REGION_STD_HPP__

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <unistd.h>
#if defined(__HIP__)
#include <hip/hip_runtime.h>
namespace std {
using ::memcpy;
using ::memset;
} // namespace std
#endif

#endif
