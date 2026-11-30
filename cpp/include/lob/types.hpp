#pragma once
// Core vocabulary types. Everything here is a fixed-size, trivially copyable POD so it can be
// moved through lock-free ring buffers with a plain memcpy and never touches the heap.

#include <cstdint>
#include <limits>
#include <type_traits>

namespace lob {

using Price = std::int64_t;      // integer fixed-point ticks; never floating point
using Qty = std::int64_t;        // signed so that arithmetic underflow is detectable
using OrderId = std::uint64_t;
using ClientId = std::uint32_t;  // 0 == anonymous (exempt from self-trade prevention)
using Timestamp = std::uint64_t; // nanoseconds (or raw counter ticks), caller-defined epoch

inline constexpr Price kMaxPrice = std::numeric_limits<Price>::max();
inline constexpr Qty kMaxQty = std::numeric_limits<Qty>::max();
inline constexpr ClientId kAnonymousClient = 0;

enum class Side : std::uint8_t { Buy = 0, Sell = 1 };

enum class OrderType : std::uint8_t {
  Limit = 0,   // match what crosses, rest the remainder
  Market = 1,  // match at any price, cancel the remainder
  IOC = 2,     // immediate-or-cancel: match what crosses at limit, cancel the remainder
  FOK = 3,     // fill-or-kill: fill the full quantity at limit or do nothing at all
};

enum class CommandType : std::uint8_t { Add = 0, Cancel = 1, Modify = 2 };

enum class RejectReason : std::uint8_t {
  None = 0,
  InvalidQty,
  InvalidPrice,
  InvalidSide,
  InvalidOrderType,
  InvalidCommand,
  DuplicateOrderId,
  UnknownOrderId,
  PoolExhausted,
  QtyOverflow,
  ReentrantCall,
};

enum class ExecType : std::uint8_t {
  Trade = 0,  // one fill; emitted before the command's terminal report
  Accepted,   // terminal report for Add
  Cancelled,  // terminal report for Cancel
  Modified,   // terminal report for Modify
  Rejected,   // terminal report for any rejected command
};

[[nodiscard]] constexpr Side opposite(Side s) noexcept {
  return s == Side::Buy ? Side::Sell : Side::Buy;
}
[[nodiscard]] constexpr bool is_valid(Side s) noexcept {
  return s == Side::Buy || s == Side::Sell;
}
[[nodiscard]] constexpr bool is_valid(OrderType t) noexcept {
  return static_cast<std::uint8_t>(t) <= static_cast<std::uint8_t>(OrderType::FOK);
}
[[nodiscard]] constexpr bool is_valid(CommandType t) noexcept {
  return static_cast<std::uint8_t>(t) <= static_cast<std::uint8_t>(CommandType::Modify);
}

[[nodiscard]] constexpr const char* to_string(RejectReason r) noexcept {
  switch (r) {
    case RejectReason::None: return "None";
    case RejectReason::InvalidQty: return "InvalidQty";
    case RejectReason::InvalidPrice: return "InvalidPrice";
    case RejectReason::InvalidSide: return "InvalidSide";
    case RejectReason::InvalidOrderType: return "InvalidOrderType";
    case RejectReason::InvalidCommand: return "InvalidCommand";
    case RejectReason::DuplicateOrderId: return "DuplicateOrderId";
    case RejectReason::UnknownOrderId: return "UnknownOrderId";
    case RejectReason::PoolExhausted: return "PoolExhausted";
    case RejectReason::QtyOverflow: return "QtyOverflow";
    case RejectReason::ReentrantCall: return "ReentrantCall";
  }
  return "Unknown";
}

struct Order {
  OrderId id{0};
  Price price{0};  // ignored for Market orders
  Qty qty{0};      // remaining (leaves) quantity
  Timestamp ts{0};
  ClientId client{kAnonymousClient};
  Side side{Side::Buy};
  OrderType type{OrderType::Limit};
};

struct Trade {
  std::uint64_t seq{0};  // engine-wide, strictly increasing trade sequence number
  OrderId maker_id{0};
  OrderId taker_id{0};
  Price price{0};  // always the resting (maker) price -> price improvement goes to the taker
  Qty qty{0};
  Timestamp ts{0};  // taker timestamp
  ClientId maker_client{0};
  ClientId taker_client{0};
  Side taker_side{Side::Buy};
};

struct L2Level {
  Price price{0};
  Qty qty{0};
  std::uint32_t order_count{0};

  friend constexpr bool operator==(const L2Level&, const L2Level&) = default;
};

struct OrderCommand {
  std::uint64_t seq{0};  // caller-defined sequence number, echoed in every ExecEvent
  OrderId id{0};
  Price price{0};
  Qty qty{0};
  Timestamp ts{0};
  ClientId client{kAnonymousClient};
  CommandType type{CommandType::Add};
  Side side{Side::Buy};
  OrderType order_type{OrderType::Limit};
};

struct ExecEvent {
  std::uint64_t seq{0};        // OrderCommand::seq that produced this event
  std::uint64_t trade_seq{0};  // Trade::seq for Trade events, else 0
  OrderId order_id{0};         // taker / command order id
  OrderId counter_id{0};       // maker id for Trade events
  Price price{0};
  Qty qty{0};        // trade qty (Trade) or filled qty (terminal report)
  Qty leaves{0};     // qty left resting after the command
  Qty cancelled{0};  // qty cancelled by the command (IOC/Market remainder, FOK kill, STP, Cancel)
  Timestamp ts{0};   // echo of OrderCommand::ts (used for end-to-end latency)
  ExecType type{ExecType::Trade};
  RejectReason reason{RejectReason::None};
  Side side{Side::Buy};
  bool stp_triggered{false};
};

// Summary of one engine operation. Trades are streamed to a TradeSink; this is the aggregate.
struct OpResult {
  Qty filled{0};
  Qty resting{0};
  Qty cancelled{0};
  std::uint64_t trades{0};
  RejectReason reject{RejectReason::None};
  bool stp_triggered{false};

  [[nodiscard]] constexpr bool accepted() const noexcept { return reject == RejectReason::None; }
  friend constexpr bool operator==(const OpResult&, const OpResult&) = default;
};

static_assert(std::is_trivially_copyable_v<Order> && std::is_standard_layout_v<Order>);
static_assert(std::is_trivially_copyable_v<Trade> && std::is_standard_layout_v<Trade>);
static_assert(std::is_trivially_copyable_v<L2Level> && std::is_standard_layout_v<L2Level>);
static_assert(std::is_trivially_copyable_v<OrderCommand> &&
              std::is_standard_layout_v<OrderCommand>);
static_assert(std::is_trivially_copyable_v<ExecEvent> && std::is_standard_layout_v<ExecEvent>);
static_assert(sizeof(OrderCommand) == 48, "OrderCommand layout changed; re-check ring sizing");

}  // namespace lob
