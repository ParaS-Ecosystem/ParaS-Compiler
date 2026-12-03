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

#ifndef __PARAS_INFO_HPP__
#define __PARAS_INFO_HPP__

#include <cstdint>
#include <string>
#include <cstddef>
#include "range.hpp"

namespace sycl {

class context;
class device;

namespace info {

enum class event_command_status : unsigned int { submitted, running, complete };

namespace event {

struct command_execution_status {
  using return_type = sycl::info::event_command_status;
};

} // namespace event

namespace event_profiling {

struct command_submit {
  using return_type = std::uint64_t;
};

struct command_start {
  using return_type = std::uint64_t;
};

struct command_end {
  using return_type = std::uint64_t;
};

} // namespace event_profiling

namespace kernel {

struct num_args {
  using return_type = std::uint32_t;
};

struct attributes {
  using return_type = std::string;
};

} // namespace kernel

namespace kernel_device_specific {

struct global_work_size {
  using return_type = range<3>;
};

struct compile_work_group_size {
  using return_type = range<3>;
};

struct work_group_size {
  using return_type = std::size_t;
};

struct preferred_work_group_size_multiple {
  using return_type = std::size_t;
};

struct private_mem_size {
  using return_type = std::size_t;
};

struct max_num_sub_groups {
  using return_type = std::uint32_t;
};

struct compile_num_sub_groups {
  using return_type = std::uint32_t;
};

struct max_sub_group_size {
  using return_type = std::uint32_t;
};

struct compile_sub_group_size {
  using return_type = std::uint32_t;
};

} // namespace kernel_device_specific

namespace queue {

struct context {
  using return_type = sycl::context;
};

struct device {
  using return_type = sycl::device;
};

} // namespace queue

using queue_context_t = queue::context;
using queue_device_t = queue::device;

} // namespace info
} // namespace sycl
#endif
