#pragma once
// GoogleTest helpers around OrderBook. Test-only code (allocation is fine here).

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "lob/order_book.hpp"

namespace lob::testing {

inline BookConfig small_config(std::size_t orders = 1024, std::size_t levels = 256,
                               bool stp = true) {
  BookConfig c;
  c.max_orders = orders;
  c.max_levels = levels;
  c.self_trade_prevention = stp;
  return c;
}

struct BookHarness {
  explicit BookHarness(const BookConfig& cfg = small_config()) : book(cfg), buffer(1U << 16) {}

  OpResult add(OrderId id, Side side, Price price, Qty qty, OrderType type = OrderType::Limit,
               ClientId client = 0, Timestamp ts = 0) {
    buffer.clear();
    const OpResult r = book.add_order(Order{id, price, qty, ts, client, side, type}, buffer);
    capture();
    return r;
  }
  OpResult buy(OrderId id, Price price, Qty qty, OrderType type = OrderType::Limit,
               ClientId client = 0) {
    return add(id, Side::Buy, price, qty, type, client);
  }
  OpResult sell(OrderId id, Price price, Qty qty, OrderType type = OrderType::Limit,
                ClientId client = 0) {
    return add(id, Side::Sell, price, qty, type, client);
  }
  OpResult cancel(OrderId id) {
    buffer.clear();
    const OpResult r = book.cancel_order(id);
    capture();
    return r;
  }
  OpResult modify(OrderId id, Price price, Qty qty, Timestamp ts = 0) {
    buffer.clear();
    const OpResult r = book.modify_order(id, price, qty, buffer, ts);
    capture();
    return r;
  }

  std::vector<L2Level> l2(Side side, std::size_t depth = 10) const {
    std::vector<L2Level> out(depth);
    out.resize(book.get_l2_side(side, out));
    return out;
  }
  std::vector<OrderId> queue(Side side, Price price) const {
    std::vector<OrderId> out(4096);
    out.resize(book.level_queue(side, price, out));
    return out;
  }
  Qty leaves(OrderId id) const {
    Order o;
    return book.get_order(id, o) ? o.qty : 0;
  }

  void capture() {
    trades.assign(buffer.trades().begin(), buffer.trades().end());
    const InvariantReport rep = book.check_invariants();
    EXPECT_TRUE(rep.ok) << "invariant violated: " << rep.what;
  }

  OrderBook book;
  TradeBuffer buffer;
  std::vector<Trade> trades;
};

}  // namespace lob::testing
