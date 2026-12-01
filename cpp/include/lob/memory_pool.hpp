#pragma once
// Fixed-capacity slab allocator with an O(1) intrusive free list.
//
// * All storage is acquired (and pre-faulted) in the constructor; allocate()/deallocate() never
//   touch the system allocator and never throw.
// * Exhaustion is reported by returning nullptr; callers must handle it explicitly.
// * Under AddressSanitizer every free slot is poisoned, so a use-after-free or double-free of a
//   pooled object is reported exactly like a heap bug.

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>

#include "lob/platform.hpp"

namespace lob {

template <typename T>
class MemoryPool {
  struct FreeNode {
    FreeNode* next;
  };
  static constexpr std::size_t kSlotAlign =
      alignof(T) > alignof(FreeNode) ? alignof(T) : alignof(FreeNode);
  static constexpr std::size_t kSlotSize =
      sizeof(T) > sizeof(FreeNode) ? sizeof(T) : sizeof(FreeNode);
  struct alignas(kSlotAlign) Slot {
    std::byte storage[kSlotSize];
  };

 public:
  explicit MemoryPool(std::size_t capacity)
      : slots_(capacity == 0 ? nullptr : std::make_unique<Slot[]>(capacity)),  // zero-filled
        capacity_(capacity) {
    if (capacity == 0) throw std::invalid_argument("MemoryPool capacity must be > 0");
    // Thread the free list in ascending address order so fresh allocations walk memory linearly.
    for (std::size_t i = capacity_; i-- > 0;) {
      free_head_ = ::new (static_cast<void*>(slots_[i].storage)) FreeNode{free_head_};
    }
    LOB_ASAN_POISON(slots_.get(), sizeof(Slot) * capacity_);
  }

  ~MemoryPool() { LOB_ASAN_UNPOISON(slots_.get(), sizeof(Slot) * capacity_); }

  MemoryPool(const MemoryPool&) = delete;
  MemoryPool& operator=(const MemoryPool&) = delete;
  MemoryPool(MemoryPool&&) = delete;
  MemoryPool& operator=(MemoryPool&&) = delete;

  // O(1). Returns a value-initialised T, or nullptr when the pool is exhausted.
  [[nodiscard]] T* allocate() noexcept {
    FreeNode* node = free_head_;
    if (LOB_UNLIKELY(node == nullptr)) return nullptr;
    LOB_ASAN_UNPOISON(node, sizeof(Slot));
    free_head_ = node->next;
    ++in_use_;
    node->~FreeNode();
    return ::new (static_cast<void*>(node)) T{};
  }

  // O(1). `p` must have been returned by allocate() on this pool and not yet deallocated.
  void deallocate(T* p) noexcept {
    assert(owns(p) && "MemoryPool::deallocate: pointer not owned by this pool");
    assert(in_use_ > 0 && "MemoryPool::deallocate: more frees than allocations");
    p->~T();
    free_head_ = ::new (static_cast<void*>(p)) FreeNode{free_head_};
    --in_use_;
    LOB_ASAN_POISON(p, sizeof(Slot));
  }

  // Integer address arithmetic: relational comparison of pointers into different objects is
  // unspecified in C++, so never compare a foreign pointer against the slab with `<`.
  [[nodiscard]] bool owns(const T* p) const noexcept {
    const auto addr = reinterpret_cast<std::uintptr_t>(p);
    const auto base = reinterpret_cast<std::uintptr_t>(slots_.get());
    const std::uintptr_t offset = addr - base;  // wraps to a huge value when addr < base
    return offset < sizeof(Slot) * capacity_ && offset % sizeof(Slot) == 0;
  }

  [[nodiscard]] std::size_t in_use() const noexcept { return in_use_; }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] std::size_t available() const noexcept { return capacity_ - in_use_; }
  [[nodiscard]] bool full() const noexcept { return in_use_ == capacity_; }

 private:
  std::unique_ptr<Slot[]> slots_;
  FreeNode* free_head_{nullptr};
  std::size_t capacity_;
  std::size_t in_use_{0};
};

}  // namespace lob
