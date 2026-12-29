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

#ifndef __PARAS_EVENT_HPP__
#define __PARAS_EVENT_HPP__

#include <memory>
#include <functional>
#include <type_traits>
#include <stdexcept>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <future>
#include <exception>
#include <chrono>
#include "backend.hpp"
#include "exception.hpp"
#include "info.hpp"
#include <thread>
#include <vector>

namespace sycl {
class event;
namespace detail {
struct queue_gpu_state {
  std::mutex mtx;
  void *stream = nullptr;
  int native_device = -1;
  bool arch_checked = false;

  std::atomic<unsigned long long> submitted{0};
  std::atomic<unsigned long long> completed{0};
  std::vector<void *> free_events;

  void (*destroy)(queue_gpu_state &) noexcept = nullptr;
  void (*wait_until)(queue_gpu_state &, unsigned long long seq,
                     void *native) = nullptr;
  bool (*is_done)(queue_gpu_state &, unsigned long long seq,
                  void *native) = nullptr;
  void (*release_event)(queue_gpu_state &, void *native) noexcept = nullptr;

  queue_gpu_state() = default;
  queue_gpu_state(const queue_gpu_state &) = delete;
  queue_gpu_state &operator=(const queue_gpu_state &) = delete;
  ~queue_gpu_state() {
    if (stream != nullptr && destroy != nullptr)
      destroy(*this);
  }

  void note_completed(unsigned long long upto) noexcept {
    unsigned long long seen = completed.load(std::memory_order_relaxed);
    while (seen < upto && !completed.compare_exchange_weak(
                              seen, upto, std::memory_order_relaxed)) {
    }
  }
};

struct event_state {
  std::shared_future<void> done;
  std::vector<event> deps;
  std::exception_ptr error;
  bool reported = false;
  std::function<void(std::vector<std::exception_ptr>)> report;
  bool profiling = false;
  std::uint64_t prof_submit = 0;
  std::atomic<std::uint64_t> prof_start{0};
  std::atomic<std::uint64_t> prof_end{0};

  std::shared_ptr<queue_gpu_state> gpu;
  std::atomic<unsigned long long> gpu_seq{0};
  std::atomic<void *> gpu_event{nullptr};

  event_state() = default;
  ~event_state();
};
} // namespace detail
class event {
  std::shared_ptr<detail::event_state> m_state =
      std::make_shared<detail::event_state>();

public:
  event() = default;
  ~event() = default;
  event(const event &) = default;
  event(event &&) = default;
  event &operator=(const event &) = default;
  event &operator=(event &&) = default;

  static event paras_async(std::shared_future<void> done,
                           std::vector<event> deps) {
    event e;
    e.m_state->done = std::move(done);
    e.m_state->deps = std::move(deps);
    return e;
  }
  std::shared_ptr<detail::event_state> paras_state() const { return m_state; }
  bool paras_has_host_task() const { return m_state->done.valid(); }
  void paras_wait_host() const {
    if (paras_has_host_task())
      m_state->done.wait();
  }
  bool paras_host_complete() const {
    return !m_state->done.valid() ||
           m_state->done.wait_for(std::chrono::seconds(0)) ==
               std::future_status::ready;
  }
  bool paras_gpu_complete() const {
    detail::event_state &s = *m_state;
    if (!s.gpu)
      return true;
    const unsigned long long seq = s.gpu_seq.load();
    if (s.gpu->completed.load(std::memory_order_relaxed) >= seq)
      return true;
    return s.gpu->is_done != nullptr &&
           s.gpu->is_done(*s.gpu, seq, s.gpu_event.load());
  }
  bool paras_complete() const {
    return paras_host_complete() && paras_gpu_complete();
  }
  void paras_attach_gpu(std::shared_ptr<detail::queue_gpu_state> st,
                        unsigned long long seq, void *native = nullptr) {
    m_state->gpu = std::move(st);
    m_state->gpu_seq.store(seq);
    m_state->gpu_event.store(native);
  }
  bool paras_has_wait_list() const { return !m_state->deps.empty(); }

  void set_dependencies(const std::vector<event> &deps) {
    m_state->deps = deps;
  }

  friend bool operator==(const event &a, const event &b) {
    return a.m_state == b.m_state;
  }
  friend bool operator!=(const event &a, const event &b) { return !(a == b); }
  const void *paras_identity() const { return m_state.get(); }

  backend get_backend() const noexcept {
#if defined(PARASDEVICE) && PARASDEVICE == 2
    return backend::hip;
#elif defined(PARASDEVICE) && PARASDEVICE == 1
    return backend::cuda;
#else
    return backend::host;
#endif
  }

  void wait() const {
    paras_wait_host();
    detail::event_state &s = *m_state;
    if (s.gpu && s.gpu->wait_until != nullptr) {
      const unsigned long long seq = s.gpu_seq.load();
      if (s.gpu->completed.load(std::memory_order_relaxed) < seq)
        s.gpu->wait_until(*s.gpu, seq, s.gpu_event.load());
    }
  }
  void wait_and_throw() const {
    wait();
    paras_report_errors();
  }
  void paras_report_errors() const {
    for (auto &d : m_state->deps)
      d.paras_report_errors();
    if (m_state->error && !m_state->reported && m_state->report) {
      m_state->reported = true;
      m_state->report({m_state->error});
    }
  }
  void
  paras_set_reporter(std::function<void(std::vector<std::exception_ptr>)> r) {
    if (!m_state->report)
      m_state->report = std::move(r);
  }

  std::vector<event> get_wait_list() { return m_state->deps; }

  static void wait(const std::vector<event> &events) {
    for (const auto &e : events)
      e.wait();
  }
  static void wait_and_throw(const std::vector<event> &events) {
    for (const auto &e : events)
      e.wait_and_throw();
  }

  template <typename Param> typename Param::return_type get_info() const {
    using R = typename Param::return_type;
    if constexpr (std::is_enum_v<R>)
      return static_cast<R>(paras_complete() ? 2 : 1);
    else
      return R();
  }

  template <typename Param>
  typename Param::return_type get_backend_info() const {
    return typename Param::return_type();
  }

  template <typename Param>
  typename Param::return_type get_profiling_info() const {
    if (!m_state->profiling)
      throw exception(make_error_code(errc::invalid),
                      "get_profiling_info: the queue was not created with "
                      "property::queue::enable_profiling");
    detail::event_state &s = *m_state;
    if constexpr (std::is_same_v<Param,
                                 info::event_profiling::command_submit>) {
      return s.prof_submit;
    } else if constexpr (std::is_same_v<Param,
                                        info::event_profiling::command_start>) {
      return s.prof_start.load();
    } else {
      wait();
      std::uint64_t end = s.prof_end.load();
      if (end == 0) {
        std::uint64_t now = paras_now_ns();
        if (now < s.prof_start.load())
          now = s.prof_start.load();
        s.prof_end.compare_exchange_strong(end, now);
        end = s.prof_end.load();
      }
      return end;
    }
  }

  void set_profiling(bool enabled) { m_state->profiling = enabled; }

  static std::uint64_t paras_now_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }
  void paras_start_profiling(std::uint64_t submit_ns) {
    m_state->profiling = true;
    m_state->prof_submit = submit_ns;
    std::uint64_t z = 0;
    m_state->prof_start.compare_exchange_strong(z, submit_ns);
  }
  void mark_complete() {}
  bool is_ready() const { return paras_complete(); }
};

namespace detail {
inline event_state::~event_state() {
  void *native = gpu_event.load();
  if (native != nullptr && gpu && gpu->release_event != nullptr)
    gpu->release_event(*gpu, native);
}

struct pending_events {
  std::mutex mtx;
  std::vector<event> events;

  std::mutex tail_mtx;
  std::optional<event> tail;
  // Snapshot under the lock, then wait or enqueue outside it. An absent
  // predecessor must not allocate a throwaway event_state.
  std::optional<event> ordered_tail(bool ordered) {
    if (!ordered)
      return std::nullopt;
    std::lock_guard<std::mutex> l(tail_mtx);
    return tail;
  }
  void set_tail(const event &e) {
    std::lock_guard<std::mutex> l(tail_mtx);
    tail = e;
  }
  void add(const event &e) {
    if (e.paras_host_complete() && !e.paras_state()->error)
      return;
    std::lock_guard<std::mutex> lock(mtx);
    events.push_back(e);
  }
  std::vector<event> finished;
  void wait_all() {
    std::vector<event> todo;
    {
      std::lock_guard<std::mutex> lock(mtx);
      todo.swap(events);
    }
    for (auto &e : todo) {
      e.wait();
      if (e.paras_state()->error && !e.paras_state()->reported) {
        std::lock_guard<std::mutex> lock(mtx);
        finished.push_back(e);
      }
    }
  }
  void report_all() {
    wait_all();
    std::vector<event> todo;
    {
      std::lock_guard<std::mutex> lock(mtx);
      todo.swap(finished);
    }
    for (auto &e : todo)
      e.paras_report_errors();
  }
};
inline pending_events &all_host_tasks() {
  static pending_events all;
  return all;
}
inline thread_local bool tl_in_host_task = false;
inline void wait_all_host_tasks() {
  if (!tl_in_host_task)
    all_host_tasks().wait_all();
}
inline void buffer_host_access_sync();
inline void gpu_device_sync();
} // namespace detail

} // namespace sycl

#endif
