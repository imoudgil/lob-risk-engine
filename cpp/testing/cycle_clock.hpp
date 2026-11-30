#pragma once
// Low-overhead monotonic tick counter for latency measurement (benchmarks / stress tests only).
//   x86-64 : RDTSC (invariant TSC), calibrated against steady_clock.
//   AArch64: CNTVCT_EL0 generic timer (24 MHz on Apple silicon => 41.67 ns resolution).
//   other  : std::chrono::steady_clock.

#include <chrono>
#include <cstdint>
#include <thread>

#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif

namespace lob::testing {

class CycleClock {
 public:
  static std::uint64_t now() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    _mm_lfence();
    const std::uint64_t t = __rdtsc();
    _mm_lfence();
    return t;
#elif defined(__aarch64__)
    std::uint64_t t;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(t) : : "memory");
    return t;
#else
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
#endif
  }

  // Nanoseconds per tick (computed once).
  static double ns_per_tick() {
    static const double value = calibrate();
    return value;
  }

  static double to_ns(std::uint64_t ticks) { return static_cast<double>(ticks) * ns_per_tick(); }

 private:
  static double calibrate() {
#if defined(__aarch64__)
    std::uint64_t freq;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(freq));
    return 1e9 / static_cast<double>(freq);
#elif defined(__x86_64__) || defined(__i386__)
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    const std::uint64_t c0 = now();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const std::uint64_t c1 = now();
    const auto t1 = clk::now();
    const double ns =
        static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    return ns / static_cast<double>(c1 - c0);
#else
    return 1.0;
#endif
  }
};

}  // namespace lob::testing
