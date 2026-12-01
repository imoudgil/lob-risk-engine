#include "lob/order_book.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <limits>
#include <random>
#include <stdexcept>

namespace lob {
namespace detail {

namespace {
// splitmix64 finaliser: full avalanche, so sequential or strided ids spread uniformly.
[[nodiscard]] inline std::uint64_t mix64(std::uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}
}  // namespace

// ---------------------------------------------------------------- OrderIndex
OrderIndex::OrderIndex(std::size_t max_entries, std::uint64_t seed)
    : mask_(0), max_entries_(max_entries), seed_(seed) {
  if (max_entries == 0 || max_entries > (std::numeric_limits<std::size_t>::max() >> 3)) {
    throw std::invalid_argument("OrderIndex: invalid max_entries");
  }
  const std::size_t slots = std::bit_ceil(std::max<std::size_t>(16, max_entries * 2));
  slots_ = std::make_unique<Slot[]>(slots);  // value-initialised: every node == nullptr
  mask_ = slots - 1;
}

std::size_t OrderIndex::home_slot(OrderId id) const noexcept {
  return static_cast<std::size_t>(mix64(id ^ seed_)) & mask_;
}

OrderNode* OrderIndex::find(OrderId id) const noexcept {
  for (std::size_t i = home_slot(id);; i = (i + 1) & mask_) {
    const Slot& s = slots_[i];
    if (s.node == nullptr) return nullptr;
    if (s.key == id) return s.node;
  }
}

bool OrderIndex::insert(OrderId id, OrderNode* node) noexcept {
  if (size_ >= max_entries_) return false;
  std::size_t i = home_slot(id);
  while (slots_[i].node != nullptr) {
    if (slots_[i].key == id) return false;
    i = (i + 1) & mask_;
  }
  slots_[i] = Slot{id, node};
  ++size_;
  return true;
}

bool OrderIndex::erase(OrderId id) noexcept {
  std::size_t i = home_slot(id);
  for (;; i = (i + 1) & mask_) {
    if (slots_[i].node == nullptr) return false;
    if (slots_[i].key == id) break;
  }
  // Backward-shift deletion: pull later members of the probe cluster into the hole whenever
  // their home slot does not lie cyclically in (hole, j].
  std::size_t j = i;
  for (;;) {
    j = (j + 1) & mask_;
    if (slots_[j].node == nullptr) break;
    const std::size_t home = home_slot(slots_[j].key);
    const bool home_in_range = (i <= j) ? (i < home && home <= j) : (i < home || home <= j);
    if (!home_in_range) {
      slots_[i] = slots_[j];
      i = j;
    }
  }
  slots_[i] = Slot{0, nullptr};
  --size_;
  return true;
}

// ---------------------------------------------------------------- LevelLadder
LevelLadder::LevelLadder(Side side, std::size_t capacity)
    : side_(side),
      capacity_(capacity),
      prices_(std::make_unique<Price[]>(capacity)),
      levels_(std::make_unique<PriceLevel*[]>(capacity)) {
  if (capacity == 0) throw std::invalid_argument("LevelLadder capacity must be > 0");
}

std::size_t LevelLadder::lower_index(Price price) const noexcept {
  // First index whose price is not worse than `price`. Activity clusters at the touch, so
  // probe the top 8 levels linearly before falling back to binary search.
  std::size_t hi = size_;
  const std::size_t scan_floor = size_ > 8 ? size_ - 8 : 0;
  while (hi > scan_floor) {
    if (worse(prices_[hi - 1], price)) return hi;
    --hi;
  }
  std::size_t lo = 0;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    if (worse(prices_[mid], price)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

PriceLevel* LevelLadder::find(Price price) const noexcept {
  const std::size_t i = lower_index(price);
  return (i < size_ && prices_[i] == price) ? levels_[i] : nullptr;
}

bool LevelLadder::insert(PriceLevel* level) noexcept {
  if (size_ == capacity_) return false;
  const std::size_t i = lower_index(level->price);
  assert((i == size_ || prices_[i] != level->price) && "duplicate price level");
  std::copy_backward(prices_.get() + i, prices_.get() + size_, prices_.get() + size_ + 1);
  std::copy_backward(levels_.get() + i, levels_.get() + size_, levels_.get() + size_ + 1);
  prices_[i] = level->price;
  levels_[i] = level;
  ++size_;
  return true;
}

void LevelLadder::erase(const PriceLevel* level) noexcept {
  const std::size_t i = lower_index(level->price);
  assert(i < size_ && levels_[i] == level && "erasing a level that is not in the ladder");
  std::copy(prices_.get() + i + 1, prices_.get() + size_, prices_.get() + i);
  std::copy(levels_.get() + i + 1, levels_.get() + size_, levels_.get() + i);
  --size_;
}

}  // namespace detail

using detail::OrderNode;
using detail::PriceLevel;

namespace {
[[nodiscard]] std::uint64_t resolve_seed(std::uint64_t configured) {
  if (configured != 0) return configured;
  std::random_device rd;
  return (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd()) ^
         0x9E3779B97F4A7C15ULL;
}
[[nodiscard]] constexpr OpResult rejected(RejectReason reason) noexcept {
  OpResult r;
  r.reject = reason;
  return r;
}
// Does a taker on `taker_side` with limit `limit` trade against a resting level at `level_px`?
[[nodiscard]] constexpr bool crosses(Side taker_side, Price limit, Price level_px) noexcept {
  return taker_side == Side::Buy ? level_px <= limit : level_px >= limit;
}
}  // namespace

// ---------------------------------------------------------------- OrderBook
OrderBook::OrderBook(const BookConfig& config)
    : config_(config),
      order_pool_(config.max_orders),
      level_pool_(config.max_levels),
      index_(config.max_orders, resolve_seed(config.hash_seed)),
      bids_(Side::Buy, config.max_levels),
      asks_(Side::Sell, config.max_levels) {}

OpResult OrderBook::add_order(const Order& order, TradeSink& sink) noexcept {
  if (LOB_UNLIKELY(in_dispatch_)) return rejected(RejectReason::ReentrantCall);
  if (LOB_UNLIKELY(!is_valid(order.side))) return rejected(RejectReason::InvalidSide);
  if (LOB_UNLIKELY(!is_valid(order.type))) return rejected(RejectReason::InvalidOrderType);
  if (LOB_UNLIKELY(order.qty <= 0)) return rejected(RejectReason::InvalidQty);
  if (LOB_UNLIKELY(order.type != OrderType::Market && order.price <= 0)) {
    return rejected(RejectReason::InvalidPrice);
  }
  if (LOB_UNLIKELY(index_.find(order.id) != nullptr)) {
    return rejected(RejectReason::DuplicateOrderId);
  }
  if (order.type == OrderType::Limit) {
    // Capacity is verified before any mutation so a Limit order is never half-processed.
    const RejectReason rr = check_rest_capacity(order.side, order.price, order.qty);
    if (LOB_UNLIKELY(rr != RejectReason::None)) return rejected(rr);
  }
  return add_unchecked(order, sink);
}

OpResult OrderBook::add_unchecked(const Order& order, TradeSink& sink) noexcept {
  OpResult r;
  if (order.type == OrderType::FOK && !can_fill_fully(order)) {
    r.cancelled = order.qty;  // killed: book untouched, no trades
    return r;
  }
  const Qty remaining = match(order, sink, r);
  r.filled = order.qty - remaining;
  if (remaining > 0) {
    if (order.type == OrderType::Limit && !r.stp_triggered) {
      rest(order, remaining);
      r.resting = remaining;
    } else {
      r.cancelled = remaining;
    }
  }
  return r;
}

RejectReason OrderBook::check_rest_capacity(Side side, Price price, Qty qty) const noexcept {
  if (order_pool_.full()) return RejectReason::PoolExhausted;
  const PriceLevel* level = ladder(side).find(price);
  if (level == nullptr) return level_pool_.full() ? RejectReason::PoolExhausted : RejectReason::None;
  if (qty > kMaxQty - level->total_qty) return RejectReason::QtyOverflow;
  return RejectReason::None;
}

bool OrderBook::can_fill_fully(const Order& taker) const noexcept {
  // Pure read-only liquidity scan in exact matching order. Self-trade prevention would stop the
  // real match at the first same-client maker, so liquidity behind it does not count.
  const detail::LevelLadder& book = ladder(opposite(taker.side));
  const bool stp = stp_applies(taker.client);
  Qty need = taker.qty;
  for (std::size_t rank = 0; rank < book.size(); ++rank) {
    const PriceLevel* level = book.at_rank(rank);
    if (!crosses(taker.side, taker.price, level->price)) return false;
    if (!stp) {
      if (level->total_qty >= need) return true;
      need -= level->total_qty;
      continue;
    }
    for (const OrderNode* n = level->head; n != nullptr; n = n->next) {
      if (n->client == taker.client) return false;
      if (n->qty >= need) return true;
      need -= n->qty;
    }
  }
  return false;
}

Qty OrderBook::match(const Order& taker, TradeSink& sink, OpResult& r) noexcept {
  detail::LevelLadder& book = ladder(opposite(taker.side));
  const bool market = taker.type == OrderType::Market;
  const bool stp = stp_applies(taker.client);
  Qty qty = taker.qty;
  while (qty > 0) {
    PriceLevel* level = book.best();
    if (level == nullptr) break;
    if (!market && !crosses(taker.side, taker.price, level->price)) break;
    OrderNode* maker = level->head;  // levels in the ladder are never empty
    if (stp && maker->client == taker.client) {
      r.stp_triggered = true;  // cancel-newest: the incoming remainder is cancelled
      break;
    }
    const Qty fill = std::min(qty, maker->qty);
    const Trade trade{++trade_seq_, maker->id,     taker.id,     level->price, fill,
                      taker.ts,     maker->client, taker.client, taker.side};
    qty -= fill;
    maker->qty -= fill;
    level->total_qty -= fill;
    if (maker->qty == 0) {
      level->head = maker->next;
      if (level->head != nullptr) {
        level->head->prev = nullptr;
      } else {
        level->tail = nullptr;
      }
      --level->count;
      index_.erase(maker->id);
      order_pool_.deallocate(maker);
      if (level->count == 0) {
        book.pop_best();
        level_pool_.deallocate(level);
      }
    }
    ++r.trades;
    // Book is fully consistent before the sink runs, so sinks may read market data.
    in_dispatch_ = true;
    sink.on_trade(trade);
    in_dispatch_ = false;
  }
  return qty;
}

void OrderBook::rest(const Order& order, Qty qty) noexcept {
  detail::LevelLadder& own = ladder(order.side);
  PriceLevel* level = own.find(order.price);
  if (level == nullptr) {
    level = level_pool_.allocate();
    assert(level != nullptr && "capacity was pre-checked");
    level->price = order.price;
    level->total_qty = 0;
    level->head = nullptr;
    level->tail = nullptr;
    level->count = 0;
    level->side = order.side;
    [[maybe_unused]] const bool ok = own.insert(level);
    assert(ok && "ladder capacity == level pool capacity");
  }
  OrderNode* node = order_pool_.allocate();
  assert(node != nullptr && "capacity was pre-checked");
  node->id = order.id;
  node->price = order.price;
  node->qty = qty;
  node->ts = order.ts;
  node->prev = level->tail;
  node->next = nullptr;
  node->level = level;
  node->client = order.client;
  node->side = order.side;
  if (level->tail != nullptr) {
    level->tail->next = node;
  } else {
    level->head = node;
  }
  level->tail = node;
  ++level->count;
  level->total_qty += qty;
  [[maybe_unused]] const bool inserted = index_.insert(order.id, node);
  assert(inserted && "duplicate id was pre-checked");
}

void OrderBook::remove_resting(OrderNode* node) noexcept {
  PriceLevel* level = node->level;
  if (node->prev != nullptr) {
    node->prev->next = node->next;
  } else {
    level->head = node->next;
  }
  if (node->next != nullptr) {
    node->next->prev = node->prev;
  } else {
    level->tail = node->prev;
  }
  level->total_qty -= node->qty;
  --level->count;
  index_.erase(node->id);
  if (level->count == 0) {
    ladder(level->side).erase(level);
    level_pool_.deallocate(level);
  }
  order_pool_.deallocate(node);
}

OpResult OrderBook::cancel_order(OrderId id) noexcept {
  if (LOB_UNLIKELY(in_dispatch_)) return rejected(RejectReason::ReentrantCall);
  OrderNode* node = index_.find(id);
  if (node == nullptr) return rejected(RejectReason::UnknownOrderId);
  OpResult r;
  r.cancelled = node->qty;
  remove_resting(node);
  return r;
}

OpResult OrderBook::modify_order(OrderId id, Price new_price, Qty new_qty, TradeSink& sink,
                                 Timestamp ts) noexcept {
  if (LOB_UNLIKELY(in_dispatch_)) return rejected(RejectReason::ReentrantCall);
  OrderNode* node = index_.find(id);
  if (node == nullptr) return rejected(RejectReason::UnknownOrderId);
  if (new_qty <= 0) return rejected(RejectReason::InvalidQty);
  if (new_price <= 0) return rejected(RejectReason::InvalidPrice);

  if (new_price == node->price && new_qty <= node->qty) {
    // Pure size reduction: keep queue position.
    node->level->total_qty -= node->qty - new_qty;
    node->qty = new_qty;
    OpResult r;
    r.resting = new_qty;
    return r;
  }

  // Priority-losing path. Validate everything first so a rejected modify leaves the original
  // order exactly as it was (never cancelled-but-not-replaced).
  const PriceLevel* old_level = node->level;
  if (new_price == node->price) {
    if (new_qty - node->qty > kMaxQty - old_level->total_qty) {
      return rejected(RejectReason::QtyOverflow);
    }
  } else {
    const PriceLevel* target = ladder(node->side).find(new_price);
    if (target == nullptr) {
      if (level_pool_.full() && old_level->count > 1) return rejected(RejectReason::PoolExhausted);
    } else if (new_qty > kMaxQty - target->total_qty) {
      return rejected(RejectReason::QtyOverflow);
    }
  }
  const Order replacement{id,          new_price,     new_qty,         ts != 0 ? ts : node->ts,
                          node->client, node->side, OrderType::Limit};
  remove_resting(node);
  assert(check_rest_capacity(replacement.side, replacement.price, replacement.qty) ==
         RejectReason::None);
  return add_unchecked(replacement, sink);
}

OpResult OrderBook::execute(const OrderCommand& cmd, TradeSink& sink) noexcept {
  switch (cmd.type) {
    case CommandType::Add:
      return add_order(Order{cmd.id, cmd.price, cmd.qty, cmd.ts, cmd.client, cmd.side,
                             cmd.order_type},
                       sink);
    case CommandType::Cancel:
      return cancel_order(cmd.id);
    case CommandType::Modify:
      return modify_order(cmd.id, cmd.price, cmd.qty, sink, cmd.ts);
  }
  return rejected(RejectReason::InvalidCommand);
}

// ---------------------------------------------------------------- market data
std::optional<Price> OrderBook::best_bid() const noexcept {
  const PriceLevel* l = bids_.best();
  return l != nullptr ? std::optional<Price>{l->price} : std::nullopt;
}

std::optional<Price> OrderBook::best_ask() const noexcept {
  const PriceLevel* l = asks_.best();
  return l != nullptr ? std::optional<Price>{l->price} : std::nullopt;
}

std::optional<Price> OrderBook::spread() const noexcept {
  const PriceLevel* b = bids_.best();
  const PriceLevel* a = asks_.best();
  if (b == nullptr || a == nullptr) return std::nullopt;
  return a->price - b->price;  // both > 0, so the difference cannot overflow
}

std::optional<Price> OrderBook::mid_price() const noexcept {
  const PriceLevel* b = bids_.best();
  const PriceLevel* a = asks_.best();
  if (b == nullptr || a == nullptr) return std::nullopt;
  return b->price + (a->price - b->price) / 2;  // never forms bid + ask (overflow-safe)
}

std::size_t OrderBook::get_l2_side(Side side, std::span<L2Level> out) const noexcept {
  const detail::LevelLadder& l = ladder(side);
  const std::size_t n = std::min(out.size(), l.size());
  for (std::size_t rank = 0; rank < n; ++rank) {
    const PriceLevel* level = l.at_rank(rank);
    out[rank] = L2Level{level->price, level->total_qty, level->count};
  }
  return n;
}

void OrderBook::get_l2_snapshot(std::size_t depth, L2Snapshot& out) const noexcept {
  const std::size_t d = std::min(depth, kMaxL2Depth);
  out.bid_depth = get_l2_side(Side::Buy, std::span<L2Level>(out.bids.data(), d));
  out.ask_depth = get_l2_side(Side::Sell, std::span<L2Level>(out.asks.data(), d));
}

bool OrderBook::get_order(OrderId id, Order& out) const noexcept {
  const OrderNode* n = index_.find(id);
  if (n == nullptr) return false;
  out = Order{n->id, n->price, n->qty, n->ts, n->client, n->side, OrderType::Limit};
  return true;
}

std::size_t OrderBook::level_queue(Side side, Price price, std::span<OrderId> out) const noexcept {
  const PriceLevel* level = ladder(side).find(price);
  if (level == nullptr) return 0;
  std::size_t i = 0;
  for (const OrderNode* n = level->head; n != nullptr && i < out.size(); n = n->next) {
    out[i++] = n->id;
  }
  return level->count;
}

InvariantReport OrderBook::check_invariants() const noexcept {
  const auto fail = [](const char* what) { return InvariantReport{false, what}; };
  std::size_t orders = 0;
  std::size_t levels = 0;
  for (const Side s : {Side::Buy, Side::Sell}) {
    const detail::LevelLadder& l = ladder(s);
    for (std::size_t i = 0; i < l.size(); ++i) {
      const PriceLevel* level = l.level_at_index(i);
      if (level == nullptr || !level_pool_.owns(level)) return fail("ladder holds foreign level");
      if (level->price != l.price_at_index(i)) return fail("ladder price mismatch");
      if (level->side != s) return fail("level on wrong side");
      if (level->price <= 0) return fail("non-positive level price");
      if (i > 0 && !l.worse(l.price_at_index(i - 1), l.price_at_index(i))) {
        return fail("ladder not strictly sorted");
      }
      if (level->count == 0 || level->head == nullptr || level->tail == nullptr) {
        return fail("empty level left in ladder");
      }
      Qty sum = 0;
      std::size_t count = 0;
      const OrderNode* prev = nullptr;
      for (const OrderNode* n = level->head; n != nullptr; n = n->next) {
        if (!order_pool_.owns(n)) return fail("level links foreign node");
        if (n->prev != prev) return fail("broken prev link");
        if (n->level != level || n->price != level->price || n->side != s) {
          return fail("node/level mismatch");
        }
        if (n->qty <= 0) return fail("non-positive resting qty");
        if (n->qty > kMaxQty - sum) return fail("level total overflow");
        if (index_.find(n->id) != n) return fail("index does not map id to node");
        sum += n->qty;
        prev = n;
        if (++count > order_pool_.capacity()) return fail("cycle in level list");
      }
      if (prev != level->tail) return fail("tail mismatch");
      if (count != level->count) return fail("level count mismatch");
      if (sum != level->total_qty) return fail("level total mismatch");
      orders += count;
      ++levels;
    }
  }
  if (orders != order_pool_.in_use()) return fail("order pool leak");
  if (orders != index_.size()) return fail("index size mismatch");
  if (levels != level_pool_.in_use()) return fail("level pool leak");
  const PriceLevel* b = bids_.best();
  const PriceLevel* a = asks_.best();
  if (b != nullptr && a != nullptr && b->price >= a->price) return fail("crossed book");
  return {};
}

}  // namespace lob
