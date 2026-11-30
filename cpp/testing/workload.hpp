#pragma once
// Deterministic test / benchmark utilities. Not part of the engine (lives outside include/lob).

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "lob/order_book.hpp"
#include "lob/types.hpp"

namespace lob::testing {

// xoshiro256** seeded through splitmix64: identical streams on every compiler / stdlib, unlike
// std::uniform_int_distribution whose output is implementation-defined.
class Rng {
 public:
  explicit Rng(std::uint64_t seed) noexcept {
    for (auto& s : s_) {
      seed += 0x9e3779b97f4a7c15ULL;
      std::uint64_t z = seed;
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      s = z ^ (z >> 31);
    }
  }
  std::uint64_t next() noexcept {
    const std::uint64_t result = std::rotl(s_[1] * 5, 7) * 9;
    const std::uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = std::rotl(s_[3], 45);
    return result;
  }
  // Uniform in [0, n). Modulo bias is < 2^-40 for the small n used here.
  std::uint64_t below(std::uint64_t n) noexcept { return n == 0 ? 0 : next() % n; }
  std::int64_t range(std::int64_t lo, std::int64_t hi) noexcept {  // inclusive
    return lo + static_cast<std::int64_t>(below(static_cast<std::uint64_t>(hi - lo) + 1));
  }
  bool percent(std::uint64_t p) noexcept { return below(100) < p; }

 private:
  std::uint64_t s_[4]{};
};

struct WorkloadConfig {
  std::uint64_t seed{42};
  Price start_mid{100'000};
  std::size_t live_window{16'384};  // power of two: max tracked resting orders
  std::uint32_t clients{16};        // client ids 0..clients-1 (0 = anonymous, exempt from STP)
  std::uint32_t bad_id_percent{1};  // share of cancels / modifies aimed at unknown ids
};

// Realistic steady-state order flow: passive limit orders clustered near a drifting mid,
// aggressive limits / IOC / market / FOK takers, cancels (mostly oldest-first) and modifies.
//
// The generator drives a private *shadow* OrderBook with every command it emits, so cancels and
// modifies target orders that are genuinely live (and modify-down uses the true resting price),
// instead of inflating throughput with cheap unknown-id rejects. Replaying the emitted stream on
// a fresh book reproduces the shadow exactly (the engine is deterministic). Generation never
// allocates after construction.
class WorkloadGenerator {
 public:
  explicit WorkloadGenerator(const WorkloadConfig& cfg)
      : rng_(cfg.seed),
        mid_(cfg.start_mid),
        clients_(cfg.clients),
        bad_id_percent_(cfg.bad_id_percent),
        cap_(std::bit_ceil(cfg.live_window)),
        live_(std::make_unique<OrderId[]>(cap_)),
        shadow_(shadow_config(cap_)) {}

  OrderCommand next() noexcept {
    OrderCommand c = build();
    (void)shadow_.execute(c, sink_);
    return c;
  }

  void fill(std::span<OrderCommand> out) noexcept {
    for (auto& c : out) c = next();
  }

  [[nodiscard]] Price mid() const noexcept { return mid_; }
  [[nodiscard]] const OrderBook& shadow() const noexcept { return shadow_; }

 private:
  static BookConfig shadow_config(std::size_t cap) {
    BookConfig b;
    b.max_orders = 2 * cap;  // resting orders <= tracked ids <= cap
    b.max_levels = 2 * cap;
    return b;
  }
  [[nodiscard]] std::size_t size() const noexcept { return head_ - tail_; }
  [[nodiscard]] bool alive(OrderId id, Order* out = nullptr) const noexcept {
    Order tmp;
    return shadow_.get_order(id, out != nullptr ? *out : tmp);
  }
  void prune_oldest() noexcept {
    while (size() != 0 && !alive(live_[tail_ & (cap_ - 1)])) ++tail_;
  }
  OrderId unknown_id() noexcept { return next_id_ + 1'000'000'000 + rng_.below(1000); }
  // Oldest live order (call prune_oldest first).
  OrderId oldest() noexcept { return size() == 0 ? unknown_id() : live_[tail_++ & (cap_ - 1)]; }
  OrderId random_alive() noexcept {
    for (int attempt = 0; attempt < 8 && size() != 0; ++attempt) {
      const OrderId id = live_[(tail_ + rng_.below(size())) & (cap_ - 1)];
      if (alive(id)) return id;
    }
    prune_oldest();
    return size() == 0 ? unknown_id() : live_[tail_ & (cap_ - 1)];
  }
  Side side() noexcept { return rng_.percent(50) ? Side::Buy : Side::Sell; }
  ClientId client() noexcept { return static_cast<ClientId>(rng_.below(clients_)); }
  Price passive_price(Side s) noexcept {
    const std::int64_t off = std::min(rng_.range(0, 24), rng_.range(0, 24));  // skew to touch
    return s == Side::Buy ? mid_ - 1 - off : mid_ + 1 + off;
  }

  OrderCommand build() noexcept {
    OrderCommand c;
    c.seq = ++seq_;
    c.ts = seq_;
    if (rng_.below(64) == 0) mid_ += rng_.percent(50) ? 1 : -1;
    if (mid_ < 1000) mid_ = 1000;
    prune_oldest();
    if (size() == cap_) return cancel(c, oldest());
    const std::uint64_t r = rng_.below(100);
    if (r < 50) return limit(c);
    if (r < 75) {
      if (rng_.percent(bad_id_percent_)) return cancel(c, unknown_id());
      return cancel(c, rng_.percent(60) ? oldest() : random_alive());
    }
    if (r < 85) return modify(c);
    if (r < 93) return taker(c, OrderType::IOC, 200);
    if (r < 96) return taker(c, OrderType::Market, 150);
    return taker(c, OrderType::FOK, 300);
  }

  OrderCommand& limit(OrderCommand& c) noexcept {
    c.type = CommandType::Add;
    c.order_type = OrderType::Limit;
    c.side = side();
    c.id = ++next_id_;
    c.client = client();
    c.qty = rng_.range(1, 100);
    if (rng_.percent(8)) {  // marketable limit
      const std::int64_t through = rng_.range(0, 3);
      c.price = c.side == Side::Buy ? mid_ + through : mid_ - through;
    } else {
      c.price = passive_price(c.side);
    }
    live_[head_++ & (cap_ - 1)] = c.id;
    return c;
  }
  OrderCommand& cancel(OrderCommand& c, OrderId id) noexcept {
    c.type = CommandType::Cancel;
    c.id = id;
    return c;
  }
  OrderCommand& modify(OrderCommand& c) noexcept {
    c.type = CommandType::Modify;
    Order o;
    c.id = rng_.percent(bad_id_percent_) ? unknown_id() : random_alive();
    if (!alive(c.id, &o)) {  // unknown id: still a valid-looking request
      c.price = mid_;
      c.qty = 10;
      return c;
    }
    c.side = o.side;
    const std::uint64_t kind = rng_.below(10);
    if (kind < 5) {  // same price, smaller size: keeps queue priority
      c.price = o.price;
      c.qty = rng_.range(1, o.qty);
    } else if (kind < 8) {  // reprice: loses priority, may cross
      c.price = passive_price(o.side);
      c.qty = rng_.range(1, 100);
    } else {  // size up at the same price: loses priority
      c.price = o.price;
      c.qty = o.qty + rng_.range(1, 100);
    }
    return c;
  }
  OrderCommand& taker(OrderCommand& c, OrderType type, std::int64_t max_qty) noexcept {
    c.type = CommandType::Add;
    c.order_type = type;
    c.side = side();
    c.id = ++next_id_;
    c.client = client();
    c.qty = rng_.range(1, max_qty);
    const std::int64_t through = rng_.range(0, 5);
    c.price = type == OrderType::Market ? 0 : (c.side == Side::Buy ? mid_ + through : mid_ - through);
    return c;
  }

  Rng rng_;
  Price mid_;
  std::uint32_t clients_;
  std::uint32_t bad_id_percent_;
  std::size_t cap_;
  std::unique_ptr<OrderId[]> live_;
  std::size_t head_{0};
  std::size_t tail_{0};
  std::uint64_t seq_{0};
  OrderId next_id_{0};
  OrderBook shadow_;
  NullTradeSink sink_;
};

}  // namespace lob::testing
