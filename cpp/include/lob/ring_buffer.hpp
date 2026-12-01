#pragma once
// Bounded lock-free single-producer / single-consumer ring buffer.
//
// Memory-ordering contract (the only synchronisation in the structure):
//   producer: write slot  ->  head.store(release)
//   consumer: head.load(acquire)  ->  read slot  ->  tail.store(release)
//   producer: tail.load(acquire)  ->  may overwrite the slot the consumer released
// Each side keeps a private cached copy of the peer index and only re-reads the shared atomic
// when the cache says the ring is full/empty, so the shared line is touched O(1) times per batch.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "lob/platform.hpp"

namespace lob {

template <typename T>
class SPSCRingBuffer {
  static_assert(std::is_trivially_copyable_v<T>, "ring slots are copied with plain stores");
  static_assert(std::atomic<std::size_t>::is_always_lock_free);

 public:
  // `capacity` must be a power of two. `initial_index` lets tests start both monotonically
  // increasing indices just below SIZE_MAX to prove wrap-around correctness.
  explicit SPSCRingBuffer(std::size_t capacity, std::size_t initial_index = 0)
      : capacity_(capacity),
        mask_(capacity - 1),
        slots_(std::has_single_bit(capacity) ? std::make_unique<T[]>(capacity) : nullptr) {
    if (!std::has_single_bit(capacity)) {
      throw std::invalid_argument("SPSCRingBuffer capacity must be a power of two");
    }
    producer_.head.store(initial_index, std::memory_order_relaxed);
    producer_.cached_tail = initial_index;
    consumer_.tail.store(initial_index, std::memory_order_relaxed);
    consumer_.cached_head = initial_index;
  }

  SPSCRingBuffer(const SPSCRingBuffer&) = delete;
  SPSCRingBuffer& operator=(const SPSCRingBuffer&) = delete;
  SPSCRingBuffer(SPSCRingBuffer&&) = delete;
  SPSCRingBuffer& operator=(SPSCRingBuffer&&) = delete;

  // ---- producer side -------------------------------------------------------------------
  [[nodiscard]] bool try_push(const T& item) noexcept {
    const std::size_t head = producer_.head.load(std::memory_order_relaxed);  // own index
    if (LOB_UNLIKELY(head - producer_.cached_tail == capacity_)) {
      producer_.cached_tail = consumer_.tail.load(std::memory_order_acquire);
      if (head - producer_.cached_tail == capacity_) return false;
    }
    slots_[head & mask_] = item;
    producer_.head.store(head + 1, std::memory_order_release);
    return true;
  }

  // Pushes up to `count` items with a single release store; returns how many were pushed.
  [[nodiscard]] std::size_t try_push_batch(const T* items, std::size_t count) noexcept {
    const std::size_t head = producer_.head.load(std::memory_order_relaxed);
    std::size_t free_slots = capacity_ - (head - producer_.cached_tail);
    if (free_slots < count) {
      producer_.cached_tail = consumer_.tail.load(std::memory_order_acquire);
      free_slots = capacity_ - (head - producer_.cached_tail);
    }
    const std::size_t n = std::min(count, free_slots);
    for (std::size_t i = 0; i < n; ++i) slots_[(head + i) & mask_] = items[i];
    if (n != 0) producer_.head.store(head + n, std::memory_order_release);
    return n;
  }

  // ---- consumer side -------------------------------------------------------------------
  [[nodiscard]] bool try_pop(T& out) noexcept {
    const std::size_t tail = consumer_.tail.load(std::memory_order_relaxed);  // own index
    if (LOB_UNLIKELY(tail == consumer_.cached_head)) {
      consumer_.cached_head = producer_.head.load(std::memory_order_acquire);
      if (tail == consumer_.cached_head) return false;
    }
    out = slots_[tail & mask_];
    consumer_.tail.store(tail + 1, std::memory_order_release);
    return true;
  }

  // Pops up to `max_count` items with a single release store; returns how many were popped.
  [[nodiscard]] std::size_t try_pop_batch(T* out, std::size_t max_count) noexcept {
    const std::size_t tail = consumer_.tail.load(std::memory_order_relaxed);
    std::size_t avail = consumer_.cached_head - tail;
    if (avail < max_count) {
      consumer_.cached_head = producer_.head.load(std::memory_order_acquire);
      avail = consumer_.cached_head - tail;
    }
    const std::size_t n = std::min(max_count, avail);
    for (std::size_t i = 0; i < n; ++i) out[i] = slots_[(tail + i) & mask_];
    if (n != 0) consumer_.tail.store(tail + n, std::memory_order_release);
    return n;
  }

  // ---- either side (approximate when the peer is concurrently active) ----------------
  [[nodiscard]] std::size_t size_approx() const noexcept {
    // tail is read first, so head >= tail; but an observer thread can be descheduled between
    // the two loads while both peers advance, so clamp to the physical capacity.
    const std::size_t tail = consumer_.tail.load(std::memory_order_acquire);
    const std::size_t head = producer_.head.load(std::memory_order_acquire);
    return std::min(head - tail, capacity_);
  }
  [[nodiscard]] bool empty_approx() const noexcept { return size_approx() == 0; }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

 private:
  // Producer-owned line: written only by the producer, read by the consumer on cache miss.
  struct alignas(kFalseSharingRange) ProducerState {
    std::atomic<std::size_t> head{0};
    std::size_t cached_tail{0};  // producer-private snapshot of consumer_.tail
  };
  // Consumer-owned line: written only by the consumer, read by the producer on cache miss.
  struct alignas(kFalseSharingRange) ConsumerState {
    std::atomic<std::size_t> tail{0};
    std::size_t cached_head{0};  // consumer-private snapshot of producer_.head
  };
  static_assert(alignof(ProducerState) >= kCacheLine && sizeof(ProducerState) == kFalseSharingRange);
  static_assert(alignof(ConsumerState) >= kCacheLine && sizeof(ConsumerState) == kFalseSharingRange);

  ProducerState producer_;
  ConsumerState consumer_;
  // Immutable after construction; on its own line so index writes never invalidate it.
  alignas(kFalseSharingRange) const std::size_t capacity_;
  const std::size_t mask_;
  const std::unique_ptr<T[]> slots_;
};

}  // namespace lob
