// Differential fuzzing: the production OrderBook vs. a deliberately naive reference oracle built
// from std::map + std::list. Every operation must yield identical results, identical trade
// sequences and identical top-10 L2 depth on both sides.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <optional>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "lob/order_book.hpp"
#include "workload.hpp"

namespace lob {
namespace {

__extension__ using i128 = __int128;
constexpr i128 kQtyMax128 = static_cast<i128>(std::numeric_limits<Qty>::max());

// ============================================================================ reference oracle
class ReferenceBook {
 public:
  struct Resting {
    OrderId id;
    Qty qty;
    ClientId client;
    Timestamp ts;
  };
  using Queue = std::list<Resting>;
  using Levels = std::map<Price, Queue>;  // ascending: best bid = last, best ask = first

  ReferenceBook(std::size_t max_orders, std::size_t max_levels, bool stp)
      : max_orders_(max_orders), max_levels_(max_levels), stp_(stp) {}

  std::vector<Trade> trades;  // trades of the most recent operation

  OpResult add(const Order& o) {
    trades.clear();
    if (o.qty <= 0) return reject(RejectReason::InvalidQty);
    if (o.type != OrderType::Market && o.price <= 0) return reject(RejectReason::InvalidPrice);
    if (where_.count(o.id) != 0) return reject(RejectReason::DuplicateOrderId);
    if (o.type == OrderType::Limit) {
      if (where_.size() >= max_orders_) return reject(RejectReason::PoolExhausted);
      Levels& own = levels(o.side);
      const auto it = own.find(o.price);
      if (it == own.end()) {
        if (bids_.size() + asks_.size() >= max_levels_) return reject(RejectReason::PoolExhausted);
      } else if (total(it->second) + o.qty > kQtyMax128) {
        return reject(RejectReason::QtyOverflow);
      }
    }
    return add_valid(o);
  }

  OpResult cancel(OrderId id) {
    trades.clear();
    const auto w = where_.find(id);
    if (w == where_.end()) return reject(RejectReason::UnknownOrderId);
    OpResult r;
    r.cancelled = erase(id, w->second.side, w->second.price).qty;
    return r;
  }

  OpResult modify(OrderId id, Price price, Qty qty, Timestamp ts) {
    trades.clear();
    const auto w = where_.find(id);
    if (w == where_.end()) return reject(RejectReason::UnknownOrderId);
    if (qty <= 0) return reject(RejectReason::InvalidQty);
    if (price <= 0) return reject(RejectReason::InvalidPrice);
    const Side side = w->second.side;
    const Price old_price = w->second.price;
    Queue& q = levels(side).at(old_price);
    auto self = std::find_if(q.begin(), q.end(), [&](const Resting& r) { return r.id == id; });
    if (price == old_price && qty <= self->qty) {
      self->qty = qty;
      OpResult r;
      r.resting = qty;
      return r;
    }
    if (price == old_price) {
      if (total(q) - self->qty + qty > kQtyMax128) return reject(RejectReason::QtyOverflow);
    } else {
      const Levels& own = levels(side);
      const auto t = own.find(price);
      if (t == own.end()) {
        const bool frees_old_level = q.size() == 1;
        if (bids_.size() + asks_.size() >= max_levels_ && !frees_old_level) {
          return reject(RejectReason::PoolExhausted);
        }
      } else if (total(t->second) + qty > kQtyMax128) {
        return reject(RejectReason::QtyOverflow);
      }
    }
    const Resting old = erase(id, side, old_price);
    return add_valid(Order{id, price, qty, ts != 0 ? ts : old.ts, old.client, side,
                           OrderType::Limit});
  }

  std::vector<L2Level> depth(Side side, std::size_t n) const {
    std::vector<L2Level> out;
    const auto emit = [&](const auto& kv) {
      if (out.size() >= n) return false;
      out.push_back(L2Level{kv.first, static_cast<Qty>(total(kv.second)),
                            static_cast<std::uint32_t>(kv.second.size())});
      return true;
    };
    if (side == Side::Buy) {
      for (auto it = bids_.rbegin(); it != bids_.rend() && emit(*it); ++it) {
      }
    } else {
      for (auto it = asks_.begin(); it != asks_.end() && emit(*it); ++it) {
      }
    }
    return out;
  }

  std::optional<Resting> find(OrderId id, Side* side = nullptr, Price* price = nullptr) const {
    const auto w = where_.find(id);
    if (w == where_.end()) return std::nullopt;
    const Queue& q = levels(w->second.side).at(w->second.price);
    for (const Resting& r : q) {
      if (r.id == id) {
        if (side != nullptr) *side = w->second.side;
        if (price != nullptr) *price = w->second.price;
        return r;
      }
    }
    return std::nullopt;
  }
  std::size_t live_orders() const { return where_.size(); }

 private:
  struct Where {
    Side side;
    Price price;
  };

  static OpResult reject(RejectReason why) {
    OpResult r;
    r.reject = why;
    return r;
  }
  static i128 total(const Queue& q) {
    i128 s = 0;
    for (const Resting& r : q) s += r.qty;
    return s;
  }
  Levels& levels(Side s) { return s == Side::Buy ? bids_ : asks_; }
  const Levels& levels(Side s) const { return s == Side::Buy ? bids_ : asks_; }
  static bool acceptable(Side taker, Price limit, Price level) {
    return taker == Side::Buy ? level <= limit : level >= limit;
  }
  Levels::iterator best_opposite(Side taker) {
    Levels& opp = levels(taker == Side::Buy ? Side::Sell : Side::Buy);
    return taker == Side::Buy ? opp.begin() : std::prev(opp.end());
  }

  bool fok_fillable(const Order& o) const {
    const Levels& opp = levels(o.side == Side::Buy ? Side::Sell : Side::Buy);
    i128 acc = 0;
    const auto visit = [&](const auto& kv, bool& done) {
      if (!acceptable(o.side, o.price, kv.first)) {
        done = true;
        return false;
      }
      for (const Resting& r : kv.second) {
        if (stp_ && o.client != 0 && r.client == o.client) {
          done = true;
          return false;
        }
        acc += r.qty;
        if (acc >= o.qty) {
          done = true;
          return true;
        }
      }
      return false;
    };
    bool done = false;
    if (o.side == Side::Buy) {
      for (auto it = opp.begin(); it != opp.end(); ++it) {
        const bool ok = visit(*it, done);
        if (done) return ok;
      }
    } else {
      for (auto it = opp.rbegin(); it != opp.rend(); ++it) {
        const bool ok = visit(*it, done);
        if (done) return ok;
      }
    }
    return false;
  }

  OpResult add_valid(const Order& o) {
    OpResult r;
    if (o.type == OrderType::FOK && !fok_fillable(o)) {
      r.cancelled = o.qty;
      return r;
    }
    Levels& opp = levels(o.side == Side::Buy ? Side::Sell : Side::Buy);
    Qty left = o.qty;
    while (left > 0 && !opp.empty()) {
      auto lvl = best_opposite(o.side);
      if (o.type != OrderType::Market && !acceptable(o.side, o.price, lvl->first)) break;
      Resting& maker = lvl->second.front();
      if (stp_ && o.client != 0 && maker.client == o.client) {
        r.stp_triggered = true;
        break;
      }
      const Qty fill = std::min(left, maker.qty);
      trades.push_back(Trade{++trade_seq_, maker.id, o.id, lvl->first, fill, o.ts, maker.client,
                             o.client, o.side});
      ++r.trades;
      left -= fill;
      maker.qty -= fill;
      if (maker.qty == 0) {
        where_.erase(maker.id);
        lvl->second.pop_front();
        if (lvl->second.empty()) opp.erase(lvl);
      }
    }
    r.filled = o.qty - left;
    if (left > 0) {
      if (o.type == OrderType::Limit && !r.stp_triggered) {
        levels(o.side)[o.price].push_back(Resting{o.id, left, o.client, o.ts});
        where_[o.id] = Where{o.side, o.price};
        r.resting = left;
      } else {
        r.cancelled = left;
      }
    }
    return r;
  }

  Resting erase(OrderId id, Side side, Price price) {
    Levels& lv = levels(side);
    auto lvl = lv.find(price);
    auto it = std::find_if(lvl->second.begin(), lvl->second.end(),
                           [&](const Resting& r) { return r.id == id; });
    const Resting copy = *it;
    lvl->second.erase(it);
    if (lvl->second.empty()) lv.erase(lvl);
    where_.erase(id);
    return copy;
  }

  Levels bids_;
  Levels asks_;
  std::unordered_map<OrderId, Where> where_;
  std::size_t max_orders_;
  std::size_t max_levels_;
  bool stp_;
  std::uint64_t trade_seq_{0};
};

// ============================================================================ fuzz driver
struct FuzzParams {
  std::uint64_t seed;
  std::size_t operations;
  std::size_t max_orders;
  std::size_t max_levels;
  bool stp;
  bool huge_values;  // draw prices / quantities near INT64_MAX
};

struct Coverage {
  std::size_t trades = 0, stp = 0, fok_killed = 0, fok_filled = 0, ioc_partial = 0,
              market = 0, cancels = 0, modify_keep = 0, modify_requeue = 0, modify_cross = 0;
  std::size_t rejects[16] = {};
};

void PrintTo(const FuzzParams& p, std::ostream* os) {
  *os << "seed=" << p.seed << " ops=" << p.operations << " orders=" << p.max_orders
      << " levels=" << p.max_levels << " stp=" << p.stp << " huge=" << p.huge_values;
}

class DifferentialFuzz : public ::testing::TestWithParam<FuzzParams> {};

Coverage run_fuzz(const FuzzParams& p) {
  BookConfig cfg;
  cfg.max_orders = p.max_orders;
  cfg.max_levels = p.max_levels;
  cfg.self_trade_prevention = p.stp;
  OrderBook book(cfg);
  ReferenceBook ref(p.max_orders, p.max_levels, p.stp);
  TradeBuffer buffer(1U << 16);
  testing::Rng rng(p.seed);
  Coverage cov;

  constexpr Price kHugeBase = std::numeric_limits<Price>::max() - 2'000;
  Price mid = p.huge_values ? kHugeBase + 1'000 : 1'000;
  OrderId next_id = 0;
  std::vector<OrderId> recent;  // ids ever added, used to target cancel / modify / duplicates
  recent.reserve(p.operations);
  std::vector<L2Level> l2(10);

  const auto pick_recent = [&]() -> OrderId {
    if (recent.empty()) return 1;
    const std::size_t window = std::min<std::size_t>(recent.size(), 4096);
    return recent[recent.size() - 1 - rng.below(window)];
  };
  const auto pick_live = [&]() -> OrderId {
    for (int attempt = 0; attempt < 16; ++attempt) {
      const OrderId id = pick_recent();
      if (ref.find(id)) return id;
    }
    return pick_recent();
  };
  const auto draw_qty = [&](std::int64_t typical_max) -> Qty {
    if (p.huge_values) {
      const std::uint64_t k = rng.below(4);
      if (k == 0) return std::numeric_limits<Qty>::max() - rng.range(0, 3);
      if (k == 1) return std::numeric_limits<Qty>::max() / 2 + rng.range(-2, 2);
      if (k == 2) return std::numeric_limits<Qty>::max() / 3;
      return rng.range(1, typical_max);
    }
    return rng.percent(8) ? rng.range(typical_max, typical_max * 10) : rng.range(1, typical_max);
  };
  const auto clamp_price = [&](std::int64_t offset) -> Price {
    // mid + offset without overflow; may legitimately be <= 0 or near INT64_MAX.
    if (offset > 0 && mid > std::numeric_limits<Price>::max() - offset) {
      return std::numeric_limits<Price>::max();
    }
    return mid + offset;
  };

  for (std::size_t step = 0; step < p.operations; ++step) {
    if (rng.below(50) == 0) mid += rng.percent(50) ? 1 : -1;
    if (!p.huge_values && mid < 40) mid = 40;
    const Timestamp ts = step + 1;
    const ClientId client = static_cast<ClientId>(rng.below(5));
    const Side side = rng.percent(50) ? Side::Buy : Side::Sell;
    const std::int64_t dir = side == Side::Buy ? -1 : 1;  // passive direction
    const std::uint64_t r = rng.below(100);

    OpResult got;
    OpResult want;
    buffer.clear();
    if (r < 54 || (r >= 90 && r < 100)) {  // ------------------------------- adds
      Order o{0, 0, 0, ts, client, side, OrderType::Limit};
      if (r < 38) {
        o.type = OrderType::Limit;
        o.price = clamp_price(dir * rng.range(-3, 10));
        o.qty = draw_qty(40);
      } else if (r < 45) {
        o.type = OrderType::IOC;
        o.price = clamp_price(-dir * rng.range(-2, 6));
        o.qty = draw_qty(120);
      } else if (r < 50) {
        o.type = OrderType::FOK;
        o.price = clamp_price(-dir * rng.range(-2, 6));
        o.qty = draw_qty(150);
      } else if (r < 54) {
        o.type = OrderType::Market;
        o.price = rng.range(-5, 5);  // garbage: must be ignored
        o.qty = draw_qty(100);
        ++cov.market;
      } else if (r < 94) {  // duplicate of a live id
        o.type = rng.percent(50) ? OrderType::Limit : OrderType::IOC;
        o.price = clamp_price(dir * rng.range(0, 5));
        o.qty = rng.range(1, 30);
      } else if (r < 97) {  // invalid fields
        o.type = static_cast<OrderType>(rng.below(4));
        o.price = rng.percent(50) ? clamp_price(dir * 2) : -rng.range(0, 3);
        o.qty = rng.percent(50) ? -rng.range(0, 3) : rng.range(1, 10);
      } else {  // reuse an arbitrary past id (live -> duplicate, dead -> accepted)
        o.type = OrderType::Limit;
        o.price = clamp_price(dir * rng.range(0, 8));
        o.qty = rng.range(1, 30);
      }
      if (r >= 90 && r < 94) {
        o.id = pick_live();
      } else if (r >= 97) {
        o.id = next_id == 0 ? 1 : 1 + rng.below(next_id);
      } else {
        o.id = ++next_id;
        recent.push_back(o.id);
      }
      want = ref.add(o);
      got = book.add_order(o, buffer);
      if (o.type == OrderType::FOK && want.accepted()) {
        ++(want.filled > 0 ? cov.fok_filled : cov.fok_killed);
      }
      if (o.type == OrderType::IOC && want.filled > 0 && want.cancelled > 0) ++cov.ioc_partial;
    } else if (r < 72) {  // ------------------------------------------------ cancel
      const OrderId id = rng.percent(85) ? pick_live() : next_id + 1 + rng.below(10);
      want = ref.cancel(id);
      got = book.cancel_order(id);
      if (want.accepted()) ++cov.cancels;
    } else {  // ------------------------------------------------------------ modify
      const OrderId id = rng.percent(95) ? pick_live() : next_id + 7;
      Side s = Side::Buy;
      Price px = mid;
      const auto cur = ref.find(id, &s, &px);
      const Qty cur_qty = cur ? cur->qty : 10;
      Price new_px = px;
      Qty new_qty = cur_qty;
      const std::uint64_t kind = rng.below(10);
      if (kind < 3) {
        new_qty = rng.range(1, std::max<Qty>(1, cur_qty));  // size down (keep priority)
      } else if (kind < 5) {
        new_qty = cur_qty + std::min<Qty>(rng.range(1, 60), std::numeric_limits<Qty>::max() - cur_qty);
      } else if (kind < 8) {
        const std::int64_t d = rng.range(-6, 6);
        new_px = (d > 0 && px > std::numeric_limits<Price>::max() - d) ? px : px + d;
        new_qty = rng.range(1, 50);
      } else if (kind < 9) {
        // unchanged
      } else {
        new_qty = rng.percent(50) ? 0 : cur_qty;
        new_px = rng.percent(50) ? -rng.range(0, 2) : px;
      }
      want = ref.modify(id, new_px, new_qty, ts);
      got = book.modify_order(id, new_px, new_qty, buffer, ts);
      if (want.accepted()) {
        if (want.trades > 0) {
          ++cov.modify_cross;
        } else if (new_px == px && new_qty <= cur_qty) {
          ++cov.modify_keep;
        } else {
          ++cov.modify_requeue;
        }
      }
    }

    // --------------------------------------------------------------- compare everything
    if (!(got == want)) {
      ADD_FAILURE() << "step " << step << " OpResult mismatch: got{reject="
                    << to_string(got.reject) << " filled=" << got.filled
                    << " resting=" << got.resting << " cancelled=" << got.cancelled
                    << " trades=" << got.trades << " stp=" << got.stp_triggered
                    << "} want{reject=" << to_string(want.reject) << " filled=" << want.filled
                    << " resting=" << want.resting << " cancelled=" << want.cancelled
                    << " trades=" << want.trades << " stp=" << want.stp_triggered << "}";
      return cov;
    }
    ++cov.rejects[static_cast<std::size_t>(want.reject)];
    cov.trades += ref.trades.size();
    if (want.stp_triggered) ++cov.stp;
    const auto got_trades = buffer.trades();
    if (buffer.dropped() != 0 || got_trades.size() != ref.trades.size()) {
      ADD_FAILURE() << "step " << step << " trade count mismatch " << got_trades.size() << " vs "
                    << ref.trades.size();
      return cov;
    }
    for (std::size_t i = 0; i < got_trades.size(); ++i) {
      const Trade& a = got_trades[i];
      const Trade& b = ref.trades[i];
      if (a.seq != b.seq || a.maker_id != b.maker_id || a.taker_id != b.taker_id ||
          a.price != b.price || a.qty != b.qty || a.maker_client != b.maker_client ||
          a.taker_client != b.taker_client || a.taker_side != b.taker_side || a.ts != b.ts) {
        ADD_FAILURE() << "step " << step << " trade " << i << " mismatch: got maker=" << a.maker_id
                      << " taker=" << a.taker_id << " px=" << a.price << " qty=" << a.qty
                      << " | want maker=" << b.maker_id << " taker=" << b.taker_id
                      << " px=" << b.price << " qty=" << b.qty;
        return cov;
      }
    }
    for (const Side s : {Side::Buy, Side::Sell}) {
      l2.assign(10, L2Level{});
      l2.resize(book.get_l2_side(s, l2));
      if (l2 != ref.depth(s, 10)) {
        ADD_FAILURE() << "step " << step << " L2 mismatch on side " << static_cast<int>(s);
        return cov;
      }
    }
    if (book.order_count() != ref.live_orders()) {
      ADD_FAILURE() << "step " << step << " live order count mismatch";
      return cov;
    }
    if (step % 4096 == 0 || step + 1 == p.operations) {
      const InvariantReport rep = book.check_invariants();
      if (!rep.ok) {
        ADD_FAILURE() << "step " << step << " invariant: " << rep.what;
        return cov;
      }
    }
  }
  return cov;
}

TEST_P(DifferentialFuzz, MatchesReferenceOracle) {
  const FuzzParams& p = GetParam();
  const Coverage cov = run_fuzz(p);
  ASSERT_FALSE(HasFailure());
  // Guard against a vacuous fuzzer: every interesting path must actually have been exercised.
  EXPECT_GT(cov.trades, p.operations / 20);
  EXPECT_GT(cov.cancels, 0U);
  EXPECT_GT(cov.market, 0U);
  EXPECT_GT(cov.fok_killed, 0U);
  EXPECT_GT(cov.fok_filled, 0U);
  EXPECT_GT(cov.modify_keep, 0U);
  EXPECT_GT(cov.modify_requeue, 0U);
  EXPECT_GT(cov.rejects[static_cast<int>(RejectReason::DuplicateOrderId)], 0U);
  EXPECT_GT(cov.rejects[static_cast<int>(RejectReason::UnknownOrderId)], 0U);
  EXPECT_GT(cov.rejects[static_cast<int>(RejectReason::InvalidQty)], 0U);
  if (!p.huge_values) {
    EXPECT_GT(cov.ioc_partial, 0U);
    EXPECT_GT(cov.rejects[static_cast<int>(RejectReason::InvalidPrice)], 0U);
  }
  // Crossing re-prices need free level capacity; the tiny-pool config rejects most of them.
  if (!p.huge_values && p.max_orders > 256) {
    EXPECT_GT(cov.modify_cross, 0U);
  }
  if (p.stp) {
    EXPECT_GT(cov.stp, 0U);
  }
  if (p.max_orders <= 256) {
    EXPECT_GT(cov.rejects[static_cast<int>(RejectReason::PoolExhausted)], 0U);
  }
  if (p.huge_values) {
    EXPECT_GT(cov.rejects[static_cast<int>(RejectReason::QtyOverflow)], 0U);
  }
  std::printf("[fuzz seed=%llu ops=%zu] trades=%zu stp=%zu fok(kill/fill)=%zu/%zu "
              "modify(keep/requeue/cross)=%zu/%zu/%zu pool_exhausted=%zu qty_overflow=%zu\n",
              static_cast<unsigned long long>(p.seed), p.operations, cov.trades, cov.stp,
              cov.fok_killed, cov.fok_filled, cov.modify_keep, cov.modify_requeue,
              cov.modify_cross, cov.rejects[static_cast<int>(RejectReason::PoolExhausted)],
              cov.rejects[static_cast<int>(RejectReason::QtyOverflow)]);
}

std::string fuzz_name(const ::testing::TestParamInfo<FuzzParams>& info) {
  static const char* const kNames[] = {"Main250k", "TightCapacity", "StpDisabled", "HugeValues"};
  return kNames[info.index];
}

INSTANTIATE_TEST_SUITE_P(
    Seeded, DifferentialFuzz,
    ::testing::Values(
        // The headline run: 250,000 commands, STP on, ample capacity.
        FuzzParams{0xC0FFEEULL, 250'000, 1U << 16, 1U << 12, true, false},
        // Tiny pools: exercises PoolExhausted on add and modify paths.
        FuzzParams{0xBADC0DEULL, 60'000, 48, 12, true, false},
        // STP disabled: self-trades are allowed and must match identically.
        FuzzParams{0x5EED5ULL, 50'000, 1U << 14, 1U << 10, false, false},
        // Prices and quantities near INT64_MAX: overflow-guard paths.
        FuzzParams{0xFEEDFACEULL, 30'000, 1U << 12, 1U << 10, true, true}),
    fuzz_name);

}  // namespace
}  // namespace lob
