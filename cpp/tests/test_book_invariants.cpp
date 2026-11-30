// Exhaustive behavioural tests for OrderBook plus unit tests for its building blocks.

#include <gtest/gtest.h>

#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

#include "book_harness.hpp"
#include "lob/memory_pool.hpp"
#include "lob/order_book.hpp"
#include "lob/ring_buffer.hpp"

namespace lob {
namespace {

using testing::BookHarness;
using testing::small_config;

void expect_trade(const Trade& t, OrderId maker, OrderId taker, Price px, Qty qty) {
  EXPECT_EQ(t.maker_id, maker);
  EXPECT_EQ(t.taker_id, taker);
  EXPECT_EQ(t.price, px);
  EXPECT_EQ(t.qty, qty);
}

// ------------------------------------------------------------------ empty book
TEST(OrderBookEmpty, MarketDataIsAbsent) {
  BookHarness h;
  EXPECT_FALSE(h.book.best_bid().has_value());
  EXPECT_FALSE(h.book.best_ask().has_value());
  EXPECT_FALSE(h.book.spread().has_value());
  EXPECT_FALSE(h.book.mid_price().has_value());
  EXPECT_TRUE(h.l2(Side::Buy).empty());
  EXPECT_TRUE(h.l2(Side::Sell).empty());
  EXPECT_EQ(h.book.order_count(), 0U);
  L2Snapshot snap;
  h.book.get_l2_snapshot(10, snap);
  EXPECT_EQ(snap.bid_depth, 0U);
  EXPECT_EQ(snap.ask_depth, 0U);
}

TEST(OrderBookEmpty, CancelAndModifyUnknownAreRejected) {
  BookHarness h;
  EXPECT_EQ(h.cancel(42).reject, RejectReason::UnknownOrderId);
  EXPECT_EQ(h.modify(42, 100, 5).reject, RejectReason::UnknownOrderId);
}

TEST(OrderBookEmpty, TakersAgainstEmptyBookAreCancelledNotRested) {
  BookHarness h;
  for (const OrderType t : {OrderType::Market, OrderType::IOC, OrderType::FOK}) {
    const OpResult r = h.buy(1, 100, 10, t);
    EXPECT_TRUE(r.accepted());
    EXPECT_EQ(r.filled, 0);
    EXPECT_EQ(r.cancelled, 10);
    EXPECT_EQ(r.resting, 0);
    EXPECT_TRUE(h.trades.empty());
  }
  EXPECT_EQ(h.book.order_count(), 0U);
}

// ------------------------------------------------------------------ resting & top of book
TEST(OrderBook, LimitOrdersRestAndReportTopOfBook) {
  BookHarness h;
  EXPECT_EQ(h.buy(1, 99, 10).resting, 10);
  EXPECT_EQ(h.buy(2, 98, 20).resting, 20);
  EXPECT_EQ(h.sell(3, 101, 5).resting, 5);
  EXPECT_EQ(h.sell(4, 102, 7).resting, 7);
  EXPECT_EQ(h.buy(5, 99, 1).resting, 1);
  EXPECT_EQ(h.book.best_bid(), 99);
  EXPECT_EQ(h.book.best_ask(), 101);
  EXPECT_EQ(h.book.spread(), 2);
  EXPECT_EQ(h.book.mid_price(), 100);
  EXPECT_EQ(h.l2(Side::Buy), (std::vector<L2Level>{{99, 11, 2}, {98, 20, 1}}));
  EXPECT_EQ(h.l2(Side::Sell), (std::vector<L2Level>{{101, 5, 1}, {102, 7, 1}}));
  EXPECT_TRUE(h.trades.empty());
}

TEST(OrderBook, MidPriceFloorsHalfTicks) {
  BookHarness h;
  h.buy(1, 100, 1);
  h.sell(2, 103, 1);
  EXPECT_EQ(h.book.mid_price(), 101);
  EXPECT_EQ(h.book.spread(), 3);
}

// ------------------------------------------------------------------ FIFO / matching
TEST(OrderBook, FifoPriorityWithinLevel) {
  BookHarness h;
  h.sell(1, 100, 10);
  h.sell(2, 100, 10);
  h.sell(3, 100, 10);
  const OpResult r = h.buy(9, 100, 25);
  EXPECT_EQ(r.filled, 25);
  EXPECT_EQ(r.resting, 0);
  ASSERT_EQ(h.trades.size(), 3U);
  expect_trade(h.trades[0], 1, 9, 100, 10);
  expect_trade(h.trades[1], 2, 9, 100, 10);
  expect_trade(h.trades[2], 3, 9, 100, 5);
  EXPECT_EQ(h.queue(Side::Sell, 100), (std::vector<OrderId>{3}));
  EXPECT_EQ(h.leaves(3), 5);
}

TEST(OrderBook, PriorityFollowsArrivalNotOrderId) {
  BookHarness h;
  h.buy(30, 50, 1);
  h.buy(10, 50, 1);
  h.buy(20, 50, 1);
  h.sell(99, 50, 3);
  ASSERT_EQ(h.trades.size(), 3U);
  EXPECT_EQ(h.trades[0].maker_id, 30U);
  EXPECT_EQ(h.trades[1].maker_id, 10U);
  EXPECT_EQ(h.trades[2].maker_id, 20U);
}

TEST(OrderBook, MultiLevelSweepExecutesAtRestingPrices) {
  BookHarness h;
  h.sell(1, 100, 5);
  h.sell(2, 101, 5);
  h.sell(3, 103, 5);
  const OpResult r = h.buy(9, 102, 20);  // limit 102: takes 100 and 101, rests 10 at 102
  ASSERT_EQ(h.trades.size(), 2U);
  expect_trade(h.trades[0], 1, 9, 100, 5);  // price improvement for the taker
  expect_trade(h.trades[1], 2, 9, 101, 5);
  EXPECT_EQ(r.filled, 10);
  EXPECT_EQ(r.resting, 10);
  EXPECT_EQ(h.book.best_bid(), 102);
  EXPECT_EQ(h.book.best_ask(), 103);
}

TEST(OrderBook, SellSweepWalksBidsDownward) {
  BookHarness h;
  h.buy(1, 100, 5);
  h.buy(2, 99, 5);
  h.buy(3, 97, 5);
  const OpResult r = h.sell(9, 98, 12);
  ASSERT_EQ(h.trades.size(), 2U);
  expect_trade(h.trades[0], 1, 9, 100, 5);
  expect_trade(h.trades[1], 2, 9, 99, 5);
  EXPECT_EQ(r.resting, 2);
  EXPECT_EQ(h.book.best_ask(), 98);
  EXPECT_EQ(h.book.best_bid(), 97);
}

TEST(OrderBook, PartialFillLeavesMakerWithRemainder) {
  BookHarness h;
  h.sell(1, 100, 50);
  const OpResult r = h.buy(2, 100, 20);
  EXPECT_EQ(r.filled, 20);
  EXPECT_EQ(h.leaves(1), 30);
  EXPECT_EQ(h.l2(Side::Sell), (std::vector<L2Level>{{100, 30, 1}}));
}

TEST(OrderBook, TradeSequenceNumbersStrictlyIncrease) {
  BookHarness h;
  std::uint64_t last = 0;
  for (OrderId i = 1; i <= 20; ++i) {
    h.sell(i, 100 + static_cast<Price>(i % 3), 1);
  }
  h.buy(100, 200, 20);
  ASSERT_EQ(h.trades.size(), 20U);
  for (const Trade& t : h.trades) {
    EXPECT_GT(t.seq, last);
    last = t.seq;
  }
  EXPECT_EQ(h.book.trade_count(), 20U);
}

// ------------------------------------------------------------------ cancel
TEST(OrderBook, CancelHeadMiddleTailPreservesRemainingFifo) {
  BookHarness h;
  for (OrderId i = 1; i <= 5; ++i) h.buy(i, 100, 10);
  EXPECT_EQ(h.cancel(1).cancelled, 10);  // head
  EXPECT_EQ(h.cancel(3).cancelled, 10);  // middle
  EXPECT_EQ(h.cancel(5).cancelled, 10);  // tail
  EXPECT_EQ(h.queue(Side::Buy, 100), (std::vector<OrderId>{2, 4}));
  EXPECT_EQ(h.l2(Side::Buy), (std::vector<L2Level>{{100, 20, 2}}));
  EXPECT_EQ(h.cancel(3).reject, RejectReason::UnknownOrderId);  // already gone
  h.sell(9, 100, 15);
  ASSERT_EQ(h.trades.size(), 2U);
  expect_trade(h.trades[0], 2, 9, 100, 10);
  expect_trade(h.trades[1], 4, 9, 100, 5);
}

TEST(OrderBook, CancellingLastOrderRemovesLevel) {
  BookHarness h;
  h.buy(1, 100, 10);
  h.buy(2, 99, 10);
  h.cancel(1);
  EXPECT_EQ(h.book.best_bid(), 99);
  EXPECT_EQ(h.book.level_count(Side::Buy), 1U);
  h.cancel(2);
  EXPECT_FALSE(h.book.best_bid().has_value());
  EXPECT_EQ(h.book.level_count(), 0U);
}

TEST(OrderBook, CancelPartiallyFilledReportsRemainingQty) {
  BookHarness h;
  h.sell(1, 100, 10);
  h.buy(2, 100, 4);
  EXPECT_EQ(h.cancel(1).cancelled, 6);
}

// ------------------------------------------------------------------ modify
TEST(OrderBook, ModifyQtyDownKeepsQueuePriority) {
  BookHarness h;
  h.buy(1, 100, 10);
  h.buy(2, 100, 10);
  h.buy(3, 100, 10);
  const OpResult r = h.modify(1, 100, 4);
  EXPECT_TRUE(r.accepted());
  EXPECT_EQ(r.resting, 4);
  EXPECT_EQ(h.queue(Side::Buy, 100), (std::vector<OrderId>{1, 2, 3}));
  EXPECT_EQ(h.l2(Side::Buy), (std::vector<L2Level>{{100, 24, 3}}));
  h.sell(9, 100, 6);
  ASSERT_EQ(h.trades.size(), 2U);
  expect_trade(h.trades[0], 1, 9, 100, 4);
  expect_trade(h.trades[1], 2, 9, 100, 2);
}

TEST(OrderBook, ModifySameValuesIsANoOpThatKeepsPriority) {
  BookHarness h;
  h.buy(1, 100, 10);
  h.buy(2, 100, 10);
  EXPECT_EQ(h.modify(1, 100, 10).resting, 10);
  EXPECT_EQ(h.queue(Side::Buy, 100), (std::vector<OrderId>{1, 2}));
}

TEST(OrderBook, ModifyQtyUpLosesPriority) {
  BookHarness h;
  h.buy(1, 100, 10);
  h.buy(2, 100, 10);
  h.buy(3, 100, 10);
  const OpResult r = h.modify(1, 100, 20);
  EXPECT_EQ(r.resting, 20);
  EXPECT_EQ(h.queue(Side::Buy, 100), (std::vector<OrderId>{2, 3, 1}));
  EXPECT_EQ(h.l2(Side::Buy), (std::vector<L2Level>{{100, 40, 3}}));
}

TEST(OrderBook, ModifyPriceChangeLosesPriorityAndCanRematch) {
  BookHarness h;
  h.buy(1, 100, 10);
  h.buy(2, 99, 10);
  h.sell(3, 105, 5);
  // Re-pricing to a different passive level puts the order at the back of that queue.
  h.modify(1, 99, 10);
  EXPECT_EQ(h.queue(Side::Buy, 99), (std::vector<OrderId>{2, 1}));
  // Re-pricing through the spread trades immediately at the resting price.
  const OpResult r = h.modify(2, 105, 8);
  EXPECT_EQ(r.filled, 5);
  EXPECT_EQ(r.resting, 3);
  ASSERT_EQ(h.trades.size(), 1U);
  expect_trade(h.trades[0], 3, 2, 105, 5);
  EXPECT_EQ(h.book.best_bid(), 105);
  EXPECT_FALSE(h.book.best_ask().has_value());
}

TEST(OrderBook, ModifyValidationLeavesOrderUntouched) {
  BookHarness h;
  h.buy(1, 100, 10);
  EXPECT_EQ(h.modify(1, 100, 0).reject, RejectReason::InvalidQty);
  EXPECT_EQ(h.modify(1, 100, -3).reject, RejectReason::InvalidQty);
  EXPECT_EQ(h.modify(1, 0, 5).reject, RejectReason::InvalidPrice);
  EXPECT_EQ(h.modify(1, -7, 5).reject, RejectReason::InvalidPrice);
  EXPECT_EQ(h.leaves(1), 10);
  EXPECT_EQ(h.book.best_bid(), 100);
}

TEST(OrderBook, ModifyUpdatesTimestampOnlyWhenPriorityIsLost) {
  BookHarness h;
  h.add(1, Side::Buy, 100, 10, OrderType::Limit, 0, 111);
  h.modify(1, 100, 5, 222);
  Order o;
  ASSERT_TRUE(h.book.get_order(1, o));
  EXPECT_EQ(o.ts, 111U);
  h.modify(1, 101, 5, 333);
  ASSERT_TRUE(h.book.get_order(1, o));
  EXPECT_EQ(o.ts, 333U);
  EXPECT_EQ(o.price, 101);
}

// ------------------------------------------------------------------ IOC / Market / FOK
TEST(OrderBook, IocRemainderIsCancelled) {
  BookHarness h;
  h.sell(1, 100, 5);
  const OpResult r = h.buy(2, 100, 8, OrderType::IOC);
  EXPECT_EQ(r.filled, 5);
  EXPECT_EQ(r.cancelled, 3);
  EXPECT_EQ(r.resting, 0);
  EXPECT_FALSE(h.book.best_bid().has_value());
  EXPECT_EQ(h.book.order_count(), 0U);
}

TEST(OrderBook, IocThatDoesNotCrossIsFullyCancelled) {
  BookHarness h;
  h.sell(1, 101, 5);
  const OpResult r = h.buy(2, 100, 8, OrderType::IOC);
  EXPECT_EQ(r.filled, 0);
  EXPECT_EQ(r.cancelled, 8);
  EXPECT_TRUE(h.trades.empty());
  EXPECT_EQ(h.leaves(1), 5);
}

TEST(OrderBook, MarketOrderSweepsAllLevelsAndCancelsRemainder) {
  BookHarness h;
  h.sell(1, 100, 5);
  h.sell(2, 200, 5);
  const OpResult r = h.buy(3, 0, 20, OrderType::Market);  // price ignored
  EXPECT_EQ(r.filled, 10);
  EXPECT_EQ(r.cancelled, 10);
  ASSERT_EQ(h.trades.size(), 2U);
  expect_trade(h.trades[0], 1, 3, 100, 5);
  expect_trade(h.trades[1], 2, 3, 200, 5);
  EXPECT_FALSE(h.book.best_ask().has_value());
  EXPECT_FALSE(h.book.best_bid().has_value());
}

TEST(OrderBook, FokInsufficientLiquidityIsKilledWithoutTouchingBook) {
  BookHarness h;
  h.sell(1, 100, 5);
  h.sell(2, 101, 5);
  const auto before = h.l2(Side::Sell);
  const OpResult r = h.buy(3, 101, 11, OrderType::FOK);
  EXPECT_TRUE(r.accepted());
  EXPECT_EQ(r.filled, 0);
  EXPECT_EQ(r.cancelled, 11);
  EXPECT_TRUE(h.trades.empty());
  EXPECT_EQ(h.l2(Side::Sell), before);
  EXPECT_EQ(h.book.trade_count(), 0U);
}

TEST(OrderBook, FokRespectsLimitPriceDuringLiquidityScan) {
  BookHarness h;
  h.sell(1, 100, 5);
  h.sell(2, 101, 5);
  EXPECT_EQ(h.buy(3, 100, 6, OrderType::FOK).cancelled, 6);
  EXPECT_TRUE(h.trades.empty());
}

TEST(OrderBook, FokExactLiquidityFillsAcrossLevels) {
  BookHarness h;
  h.sell(1, 100, 5);
  h.sell(2, 101, 5);
  const OpResult r = h.buy(3, 101, 10, OrderType::FOK);
  EXPECT_EQ(r.filled, 10);
  EXPECT_EQ(r.cancelled, 0);
  ASSERT_EQ(h.trades.size(), 2U);
  EXPECT_EQ(h.book.order_count(), 0U);
}

TEST(OrderBook, FokBlockedBySelfTradeIsKilledWithoutPartialFill) {
  BookHarness h;
  h.sell(1, 100, 5, OrderType::Limit, 7);
  h.sell(2, 100, 5, OrderType::Limit, 9);
  h.sell(3, 100, 5, OrderType::Limit, 8);
  // 15 lots exist but STP would stop the match at order 2 (client 9) after 5 lots.
  const OpResult killed = h.buy(4, 100, 6, OrderType::FOK, 9);
  EXPECT_EQ(killed.filled, 0);
  EXPECT_EQ(killed.cancelled, 6);
  EXPECT_TRUE(h.trades.empty());
  EXPECT_EQ(h.l2(Side::Sell), (std::vector<L2Level>{{100, 15, 3}}));
  // Exactly the liquidity in front of the self order is fine.
  const OpResult ok = h.buy(5, 100, 5, OrderType::FOK, 9);
  EXPECT_EQ(ok.filled, 5);
  EXPECT_FALSE(ok.stp_triggered);
}

// ------------------------------------------------------------------ self-trade prevention
TEST(OrderBook, StpCancelsIncomingAndLeavesRestingUntouched) {
  BookHarness h;
  h.sell(1, 100, 10, OrderType::Limit, 5);
  const OpResult r = h.buy(2, 100, 5, OrderType::Limit, 5);
  EXPECT_TRUE(r.accepted());
  EXPECT_TRUE(r.stp_triggered);
  EXPECT_EQ(r.filled, 0);
  EXPECT_EQ(r.cancelled, 5);
  EXPECT_EQ(r.resting, 0);
  EXPECT_TRUE(h.trades.empty());
  EXPECT_EQ(h.leaves(1), 10);
  EXPECT_FALSE(h.book.best_bid().has_value());
}

TEST(OrderBook, StpKeepsTradesExecutedBeforeTheSelfMatch) {
  BookHarness h;
  h.sell(1, 100, 5, OrderType::Limit, 1);
  h.sell(2, 100, 5, OrderType::Limit, 2);
  const OpResult r = h.buy(3, 100, 8, OrderType::Limit, 2);
  ASSERT_EQ(h.trades.size(), 1U);
  expect_trade(h.trades[0], 1, 3, 100, 5);
  EXPECT_TRUE(r.stp_triggered);
  EXPECT_EQ(r.filled, 5);
  EXPECT_EQ(r.cancelled, 3);
  EXPECT_EQ(h.leaves(2), 5);
  EXPECT_FALSE(h.book.best_bid().has_value());
}

TEST(OrderBook, AnonymousClientIsExemptFromStp) {
  BookHarness h;
  h.sell(1, 100, 5, OrderType::Limit, 0);
  const OpResult r = h.buy(2, 100, 5, OrderType::Limit, 0);
  EXPECT_EQ(r.filled, 5);
  EXPECT_FALSE(r.stp_triggered);
}

TEST(OrderBook, StpCanBeDisabled) {
  BookHarness h(small_config(64, 16, /*stp=*/false));
  h.sell(1, 100, 5, OrderType::Limit, 4);
  const OpResult r = h.buy(2, 100, 5, OrderType::Limit, 4);
  EXPECT_EQ(r.filled, 5);
  EXPECT_FALSE(r.stp_triggered);
}

TEST(OrderBook, StpAppliesToMarketAndIocTakers) {
  BookHarness h;
  h.sell(1, 100, 5, OrderType::Limit, 3);
  EXPECT_TRUE(h.buy(2, 0, 5, OrderType::Market, 3).stp_triggered);
  EXPECT_TRUE(h.buy(3, 100, 5, OrderType::IOC, 3).stp_triggered);
  EXPECT_EQ(h.leaves(1), 5);
}

// ------------------------------------------------------------------ validation
TEST(OrderBook, DuplicateLiveOrderIdIsRejected) {
  BookHarness h;
  EXPECT_TRUE(h.buy(1, 100, 10).accepted());
  EXPECT_EQ(h.buy(1, 99, 10).reject, RejectReason::DuplicateOrderId);
  EXPECT_EQ(h.sell(1, 100, 10, OrderType::IOC).reject, RejectReason::DuplicateOrderId);
  EXPECT_EQ(h.leaves(1), 10);
  EXPECT_TRUE(h.trades.empty());
  h.cancel(1);
  EXPECT_TRUE(h.buy(1, 99, 10).accepted());  // ids are reusable once no longer live
}

TEST(OrderBook, NonPositivePriceAndQtyAreRejected) {
  BookHarness h;
  for (const OrderType t : {OrderType::Limit, OrderType::IOC, OrderType::FOK}) {
    EXPECT_EQ(h.buy(1, 100, 0, t).reject, RejectReason::InvalidQty);
    EXPECT_EQ(h.buy(1, 100, -5, t).reject, RejectReason::InvalidQty);
    EXPECT_EQ(h.buy(1, 0, 5, t).reject, RejectReason::InvalidPrice);
    EXPECT_EQ(h.buy(1, -1, 5, t).reject, RejectReason::InvalidPrice);
    EXPECT_EQ(h.buy(1, std::numeric_limits<Price>::min(), 5, t).reject,
              RejectReason::InvalidPrice);
  }
  EXPECT_EQ(h.buy(1, 100, 0, OrderType::Market).reject, RejectReason::InvalidQty);
  EXPECT_TRUE(h.buy(1, -100, 5, OrderType::Market).accepted());  // price ignored for Market
  EXPECT_EQ(h.book.order_count(), 0U);
}

TEST(OrderBook, InvalidEnumValuesAreRejected) {
  BookHarness h;
  NullTradeSink sink;
  Order o{1, 100, 5, 0, 0, static_cast<Side>(7), OrderType::Limit};
  EXPECT_EQ(h.book.add_order(o, sink).reject, RejectReason::InvalidSide);
  o.side = Side::Buy;
  o.type = static_cast<OrderType>(9);
  EXPECT_EQ(h.book.add_order(o, sink).reject, RejectReason::InvalidOrderType);
  OrderCommand c;
  c.type = static_cast<CommandType>(5);
  EXPECT_EQ(h.book.execute(c, sink).reject, RejectReason::InvalidCommand);
}

// ------------------------------------------------------------------ int64 extremes
TEST(OrderBook, LargeInt64TicksAreOverflowSafe) {
  BookHarness h;
  constexpr Price kTop = std::numeric_limits<Price>::max();
  h.buy(1, 1, 5);
  h.sell(2, kTop, 5);
  EXPECT_EQ(h.book.spread(), kTop - 1);
  EXPECT_EQ(h.book.mid_price(), 1 + (kTop - 1) / 2);  // no (bid + ask) overflow
  // A buy limited at INT64_MAX crosses the INT64_MAX ask.
  const OpResult r = h.buy(3, kTop, 5);
  EXPECT_EQ(r.filled, 5);
  ASSERT_EQ(h.trades.size(), 1U);
  EXPECT_EQ(h.trades[0].price, kTop);
}

TEST(OrderBook, LevelQuantityOverflowIsRejected) {
  BookHarness h;
  constexpr Qty kBig = std::numeric_limits<Qty>::max();
  EXPECT_EQ(h.sell(1, 100, kBig).resting, kBig);
  EXPECT_EQ(h.sell(2, 100, 1).reject, RejectReason::QtyOverflow);
  EXPECT_EQ(h.l2(Side::Sell), (std::vector<L2Level>{{100, kBig, 1}}));
  EXPECT_TRUE(h.sell(3, 101, kBig).accepted());  // other level is fine
  // FOK liquidity scan over two INT64_MAX levels must not overflow.
  const OpResult fok = h.buy(4, 101, kBig, OrderType::FOK);
  EXPECT_EQ(fok.filled, kBig);
  ASSERT_EQ(h.trades.size(), 1U);
  EXPECT_EQ(h.leaves(3), kBig);
  EXPECT_FALSE(h.book.best_ask() == 100);
}

TEST(OrderBook, MarketSweepWithMaxQty) {
  BookHarness h;
  constexpr Qty kBig = std::numeric_limits<Qty>::max();
  h.sell(1, 100, kBig - 10);
  h.sell(2, 101, 7);
  const OpResult r = h.buy(3, 0, kBig, OrderType::Market);
  EXPECT_EQ(r.filled, kBig - 3);
  EXPECT_EQ(r.cancelled, 3);
  EXPECT_EQ(h.book.order_count(), 0U);
}

// ------------------------------------------------------------------ capacity
TEST(OrderBook, OrderPoolExhaustionIsReportedNotThrown) {
  BookHarness h(small_config(/*orders=*/4, /*levels=*/16));
  for (OrderId i = 1; i <= 4; ++i) EXPECT_TRUE(h.buy(i, 100 - static_cast<Price>(i), 1).accepted());
  const auto before = h.l2(Side::Buy);
  EXPECT_EQ(h.buy(5, 90, 1).reject, RejectReason::PoolExhausted);
  // Conservative pre-check: a marketable limit is also refused while the pool is full.
  EXPECT_EQ(h.sell(6, 99, 1).reject, RejectReason::PoolExhausted);
  EXPECT_EQ(h.l2(Side::Buy), before);
  // Takers that never rest still work and free capacity.
  EXPECT_EQ(h.sell(7, 99, 1, OrderType::IOC).filled, 1);
  EXPECT_TRUE(h.buy(5, 90, 1).accepted());
}

TEST(OrderBook, LevelPoolExhaustionIsReportedNotThrown) {
  BookHarness h(small_config(/*orders=*/16, /*levels=*/2));
  EXPECT_TRUE(h.buy(1, 100, 1).accepted());
  EXPECT_TRUE(h.sell(2, 101, 1).accepted());
  EXPECT_EQ(h.buy(3, 99, 1).reject, RejectReason::PoolExhausted);
  EXPECT_TRUE(h.buy(4, 100, 1).accepted());  // joins an existing level
  h.cancel(2);
  EXPECT_TRUE(h.buy(3, 99, 1).accepted());
}

// ------------------------------------------------------------------ L2
TEST(OrderBook, L2SnapshotDepthIsClamped) {
  BookHarness h(small_config(4096, 512));
  for (Price p = 1; p <= 100; ++p) {
    h.buy(static_cast<OrderId>(p), p, p);
    h.sell(static_cast<OrderId>(1000 + p), 200 + p, 1);
  }
  L2Snapshot snap;
  h.book.get_l2_snapshot(0, snap);
  EXPECT_EQ(snap.bid_depth, 0U);
  h.book.get_l2_snapshot(3, snap);
  ASSERT_EQ(snap.bid_depth, 3U);
  EXPECT_EQ(snap.bids[0], (L2Level{100, 100, 1}));
  EXPECT_EQ(snap.bids[2], (L2Level{98, 98, 1}));
  EXPECT_EQ(snap.asks[0], (L2Level{201, 1, 1}));
  h.book.get_l2_snapshot(100000, snap);
  EXPECT_EQ(snap.bid_depth, kMaxL2Depth);
  EXPECT_EQ(snap.ask_depth, kMaxL2Depth);
  EXPECT_EQ(snap.bids[kMaxL2Depth - 1].price, 100 - static_cast<Price>(kMaxL2Depth) + 1);
}

TEST(OrderBook, DeepLadderInsertAndRemoveKeepsOrdering) {
  BookHarness h(small_config(8192, 4096));
  // Insert prices in a scrambled order to hit both the linear-scan and binary-search paths.
  std::set<Price> live;
  for (std::int64_t k = 0; k < 1500; ++k) {
    const Price p = 1 + (k * 7919) % 1500;
    h.buy(static_cast<OrderId>(k + 1), p, 1);
    live.insert(p);
  }
  EXPECT_EQ(h.book.level_count(Side::Buy), live.size());
  EXPECT_EQ(h.book.best_bid(), *live.rbegin());
  for (std::int64_t k = 0; k < 1500; k += 2) h.cancel(static_cast<OrderId>(k + 1));
  const auto top = h.l2(Side::Buy, 64);
  for (std::size_t i = 1; i < top.size(); ++i) EXPECT_GT(top[i - 1].price, top[i].price);
}

// ------------------------------------------------------------------ building blocks
TEST(MemoryPool, AllocatesToCapacityThenReturnsNull) {
  MemoryPool<detail::OrderNode> pool(3);
  auto* a = pool.allocate();
  auto* b = pool.allocate();
  auto* c = pool.allocate();
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_NE(c, nullptr);
  EXPECT_EQ(pool.allocate(), nullptr);
  EXPECT_EQ(pool.in_use(), 3U);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(a) % alignof(detail::OrderNode), 0U);
  pool.deallocate(b);
  EXPECT_EQ(pool.in_use(), 2U);
  EXPECT_EQ(pool.allocate(), b);  // LIFO reuse keeps the hottest line
  EXPECT_TRUE(pool.owns(a));
  int unrelated = 0;
  EXPECT_FALSE(pool.owns(reinterpret_cast<const detail::OrderNode*>(&unrelated)));
  pool.deallocate(a);
  pool.deallocate(b);
  pool.deallocate(c);
  EXPECT_EQ(pool.in_use(), 0U);
  EXPECT_EQ(pool.available(), 3U);
}

TEST(MemoryPool, ZeroCapacityThrowsAtConstruction) {
  EXPECT_THROW(MemoryPool<int> pool(0), std::invalid_argument);
}

TEST(SpscRingBuffer, RejectsNonPowerOfTwoCapacity) {
  EXPECT_THROW(SPSCRingBuffer<int> rb(3), std::invalid_argument);
  EXPECT_THROW(SPSCRingBuffer<int> rb(0), std::invalid_argument);
}

TEST(SpscRingBuffer, FifoFullAndEmptyBehaviour) {
  SPSCRingBuffer<int> rb(4);
  int v = 0;
  EXPECT_FALSE(rb.try_pop(v));
  for (int i = 0; i < 4; ++i) EXPECT_TRUE(rb.try_push(i));
  EXPECT_FALSE(rb.try_push(99));
  EXPECT_EQ(rb.size_approx(), 4U);
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(rb.try_pop(v));
    EXPECT_EQ(v, i);
  }
  EXPECT_TRUE(rb.empty_approx());
}

TEST(SpscRingBuffer, BatchOperationsWrapAround) {
  SPSCRingBuffer<int> rb(8);
  int in[16];
  int out[16];
  for (int i = 0; i < 16; ++i) in[i] = i;
  EXPECT_EQ(rb.try_push_batch(in, 6), 6U);
  EXPECT_EQ(rb.try_pop_batch(out, 4), 4U);
  EXPECT_EQ(rb.try_push_batch(in + 6, 10), 6U);  // only 6 free slots, crosses the wrap point
  EXPECT_EQ(rb.try_pop_batch(out + 4, 16), 8U);
  for (int i = 0; i < 12; ++i) EXPECT_EQ(out[i], i);
  EXPECT_EQ(rb.try_pop_batch(out, 16), 0U);
}

TEST(OrderIndex, InsertFindEraseUnderChurn) {
  detail::OrderIndex index(1000);
  std::vector<detail::OrderNode> nodes(1000);
  for (OrderId i = 0; i < 1000; ++i) ASSERT_TRUE(index.insert(i * 4096, &nodes[i]));
  EXPECT_FALSE(index.insert(1, &nodes[0]));  // full (max entries reached)
  EXPECT_FALSE(index.insert(0, &nodes[0]));  // duplicate
  for (OrderId i = 0; i < 1000; i += 3) EXPECT_TRUE(index.erase(i * 4096));
  EXPECT_FALSE(index.erase(3 * 4096));
  for (OrderId i = 0; i < 1000; ++i) {
    EXPECT_EQ(index.find(i * 4096), i % 3 == 0 ? nullptr : &nodes[i]) << i;
  }
}

}  // namespace
}  // namespace lob
