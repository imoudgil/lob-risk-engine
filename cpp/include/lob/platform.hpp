#pragma once
// Platform constants and tiny portability helpers shared by the engine.

#include <cstddef>

namespace lob {

// Minimum padding unit for shared, independently written fields (x86-64 / most ARM L1 line).
inline constexpr std::size_t kCacheLine = 64;

// Separation used between producer- and consumer-owned hot state. Apple M-series cores use
// 128-byte L1 lines and Intel's L2 adjacent-line prefetcher pulls 64-byte lines in pairs, so
// 128 bytes is the smallest distance that is free of false sharing on every supported target.
inline constexpr std::size_t kFalseSharingRange = 128;
static_assert(kFalseSharingRange % kCacheLine == 0);

#if defined(__GNUC__) || defined(__clang__)
#define LOB_LIKELY(x) __builtin_expect(!!(x), 1)
#define LOB_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define LOB_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define LOB_LIKELY(x) (x)
#define LOB_UNLIKELY(x) (x)
#define LOB_ALWAYS_INLINE inline
#endif

// Spin-wait hint: lowers power and yields pipeline resources to the sibling hyper-thread.
LOB_ALWAYS_INLINE void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  __asm__ __volatile__("" ::: "memory");
#endif
}

}  // namespace lob

// AddressSanitizer manual poisoning (used by MemoryPool to catch use-after-free of pool slots).
#if defined(__SANITIZE_ADDRESS__)
#define LOB_ASAN_ENABLED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define LOB_ASAN_ENABLED 1
#endif
#endif

#if defined(LOB_ASAN_ENABLED)
#include <sanitizer/asan_interface.h>
#define LOB_ASAN_POISON(addr, size) ASAN_POISON_MEMORY_REGION((addr), (size))
#define LOB_ASAN_UNPOISON(addr, size) ASAN_UNPOISON_MEMORY_REGION((addr), (size))
#else
#define LOB_ASAN_POISON(addr, size) ((void)(addr), (void)(size))
#define LOB_ASAN_UNPOISON(addr, size) ((void)(addr), (void)(size))
#endif
