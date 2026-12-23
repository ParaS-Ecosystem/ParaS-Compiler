// SPDX-License-Identifier: Apache-2.0
/* Host regression test, run from the repository root
   clang++ -std=c++20 -O2 -pthread -Iinclude tests/submission.cpp \
     src/pruntime_system/{device,gpu_detection}.cpp -o /tmp/paras-submit
   /tmp/paras-submit
*/

#include <sycl/sycl.hpp>
#if PARAS_GPU_BACKEND
#include <kem_gpu/gpu_threadpool.hpp>
#else
#include <kem/threadpool.hpp>
#endif

#include <atomic>
#include <cassert>
#include <memory>
#include <stdexcept>
#include <vector>

struct NoOp {
  PARAS_KERNEL_HD void operator()(sycl::nd_item<1>) const {}
};

template <typename F> void expect_error(sycl::errc expected, F work) {
  try {
    work();
  } catch (const sycl::exception &e) {
    assert(e.code() == sycl::make_error_code(expected));
    return;
  }
  assert(false && "expected a SYCL exception");
}

template <typename Queue> void check_submission(const sycl::device &dev) {
  using namespace sycl::info::event_profiling;
  const sycl::nd_range<1> grid{sycl::range<1>(1), sycl::range<1>(1)};
  Queue q(dev);
  auto first =
      q.submit([&](sycl::handler &h) { h.parallel_for(grid, NoOp{}); });
  auto next = q.submit([&](sycl::handler &h) {
    h.depends_on(first);
    h.parallel_for(grid, NoOp{});
  });
  next.wait_and_throw();
  assert(first != next);
  assert(next.get_wait_list() == std::vector<sycl::event>{first});
  expect_error(sycl::errc::invalid,
               [&] { first.template get_profiling_info<command_submit>(); });

  Queue ordered(dev,
                sycl::property_list{sycl::property::queue::in_order{},
                                    sycl::property::queue::enable_profiling{}});
  std::atomic<int> phase{0};
  ordered.submit([&](sycl::handler &h) { h.host_task([&] { phase = 1; }); });
  auto last = ordered.submit([&](sycl::handler &h) {
    h.host_task([&] {
      assert(phase == 1);
      phase = 2;
    });
  });
  last.wait_and_throw();
  assert(phase == 2);
  auto submit = last.template get_profiling_info<command_submit>();
  assert(submit > 0 &&
         submit <= last.template get_profiling_info<command_end>());

  // Direct threadpool launches use a separate profiling path from submit().
  auto plain = q.parallel_for(grid, NoOp{});
  plain.wait_and_throw();
  expect_error(sycl::errc::invalid,
               [&] { plain.template get_profiling_info<command_submit>(); });
  auto profiled = ordered.parallel_for(grid, NoOp{});
  profiled.wait_and_throw();
  const auto start = profiled.template get_profiling_info<command_submit>();
  assert(start > 0 &&
         start <= profiled.template get_profiling_info<command_end>());

  expect_error(sycl::errc::nd_range, [&] {
    sycl::range<1> big(dev.get_info<sycl::info::device::max_work_group_size>() +
                       1);
    q.submit([&](sycl::handler &h) {
      h.parallel_for(sycl::nd_range<1>{big, big}, NoOp{});
    });
  });
  expect_error(sycl::errc::kernel_not_supported, [&] {
    sycl::kernel_bundle<sycl::bundle_state::executable> empty(
        std::make_shared<sycl::detail::bundle_impl>());
    q.submit([&](sycl::handler &h) {
      h.use_kernel_bundle(empty);
      h.parallel_for(grid, NoOp{});
    });
  });
}

int main() {
#if PARAS_GPU_BACKEND
  sycl::device dev(sycl::gpu_selector_v);
  check_submission<cuda_threadpool>(dev);

  // Exercise all three entry points emitted by ParaSSubmitHandler.
  cuda_threadpool pool(dev);
  auto launch = [](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>{sycl::range<1>(1), sycl::range<1>(1)},
                   NoOp{});
  };
  auto a = pool.spawn_1D(launch);
  auto b = pool.spawn_1D_event(launch);
  auto c = pool.spawn_ND([](sycl::handler &h) {
    h.parallel_for(sycl::range<2>(1, 1), [] PARAS_KERNEL_HD(sycl::id<2>) {});
  });
  assert(a != b && b != c && a != c);
  sycl::event::wait_and_throw({a, b, c});
#else
  sycl::device dev(sycl::cpu_selector_v);
  check_submission<threadpool>(dev);
#endif
  check_submission<sycl::queue>(dev);

  sycl::handler h;
  auto fallback = h.paras_take_event();
  assert(fallback == h.paras_take_event());

  int reported = 0;
  sycl::queue q(
      dev, [&](sycl::exception_list errors) { reported += errors.size(); });
  auto failed = q.submit([](sycl::handler &h) {
    h.host_task([] { throw std::runtime_error("host task failed"); });
  });
  failed.wait_and_throw();
  failed.wait_and_throw();
  assert(reported == 1);
}
