// pybind11 module `lob_engine`: exposes OrderBook with a vectorised batch API so Python never pays
// per-order call overhead. The C++ engine itself is unchanged; this file is the only place where
// the Python boundary (and its allocations) lives.
//
// Thread-safety / buffer rules (audited):
//   * Input arrays are copied into C++ while the GIL is held, so another Python thread mutating
//     the caller's array cannot race with matching.
//   * Matching runs with the GIL released, guarded by a per-book mutex (books are not shared
//     across C++ threads otherwise). The mutex is always taken *after* releasing the GIL, so no
//     GIL <-> mutex lock-order inversion is possible.
//   * Every enum / id / client field is range-checked *before* narrowing, so e.g. side=256 cannot
//     wrap to Side::Buy.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "lob/order_book.hpp"

namespace py = pybind11;

namespace {

using lob::ClientId;
using lob::CommandType;
using lob::OpResult;
using lob::OrderCommand;
using lob::OrderType;
using lob::RejectReason;
using lob::Side;
using lob::Trade;

constexpr py::ssize_t kCmdCols = 7;     // cmd, order_id, side, order_type, price, qty, client
constexpr py::ssize_t kResultCols = 6;  // reject, filled, resting, cancelled, trades, stp
constexpr py::ssize_t kTradeCols = 9;   // seq, maker, taker, price, qty, maker_cl, taker_cl,
                                        // taker_side, batch_row

struct TapeEntry {
  Trade trade;
  std::int64_t row;
};

class TapeSink final : public lob::TradeSink {
 public:
  explicit TapeSink(std::vector<TapeEntry>& tape) : tape_(tape) {}
  void on_trade(const Trade& t) noexcept override {
    try {
      tape_.push_back(TapeEntry{t, row});
    } catch (...) {  // bad_alloc in the binding layer must not terminate the interpreter
      overflowed = true;
    }
  }
  std::int64_t row = 0;
  bool overflowed = false;

 private:
  std::vector<TapeEntry>& tape_;
};

py::dict result_dict(const OpResult& r, const std::vector<TapeEntry>& tape) {
  py::dict d;
  d["accepted"] = r.accepted();
  d["reject"] = r.reject;
  d["filled"] = r.filled;
  d["resting"] = r.resting;
  d["cancelled"] = r.cancelled;
  d["stp_triggered"] = r.stp_triggered;
  py::list trades;
  for (const TapeEntry& e : tape) {
    trades.append(py::make_tuple(e.trade.seq, e.trade.maker_id, e.trade.taker_id, e.trade.price,
                                 e.trade.qty, e.trade.maker_client, e.trade.taker_client,
                                 e.trade.taker_side));
  }
  d["trades"] = trades;
  return d;
}

py::array_t<std::int64_t> trades_array(const std::vector<TapeEntry>& tape) {
  py::array_t<std::int64_t> out({static_cast<py::ssize_t>(tape.size()), kTradeCols});
  std::int64_t* p = out.mutable_data();
  for (const TapeEntry& e : tape) {
    *p++ = static_cast<std::int64_t>(e.trade.seq);
    *p++ = static_cast<std::int64_t>(e.trade.maker_id);
    *p++ = static_cast<std::int64_t>(e.trade.taker_id);
    *p++ = e.trade.price;
    *p++ = e.trade.qty;
    *p++ = e.trade.maker_client;
    *p++ = e.trade.taker_client;
    *p++ = static_cast<std::int64_t>(e.trade.taker_side);
    *p++ = e.row;
  }
  return out;
}

class PyOrderBook {
 public:
  PyOrderBook(std::size_t max_orders, std::size_t max_levels, bool stp)
      : book_(make_config(max_orders, max_levels, stp)) {}

  // ---- vectorised ingestion --------------------------------------------------------------
  py::tuple process_batch(const py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>&
                              commands) {
    if (commands.ndim() != 2 || commands.shape(1) != kCmdCols) {
      throw py::value_error("commands must be an int64 array of shape (N, 7): "
                            "[cmd, order_id, side, order_type, price, qty, client]");
    }
    const py::ssize_t n = commands.shape(0);
    // Snapshot the caller's buffer while holding the GIL (see header comment).
    std::vector<std::int64_t> rows(commands.data(), commands.data() + n * kCmdCols);
    py::array_t<std::int64_t> results({n, kResultCols});
    std::int64_t* res = results.mutable_data();  // private until returned: safe without GIL
    std::vector<TapeEntry> tape;
    // Bounded up-front reservation: 2 trades/command is typical, but a huge batch must not
    // eagerly reserve gigabytes; the vector grows geometrically beyond the cap if needed.
    constexpr std::size_t kMaxReserve = std::size_t{1} << 20;
    tape.reserve(std::min(static_cast<std::size_t>(n) * 2 + 16, kMaxReserve));
    bool overflowed = false;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mu_);
      TapeSink sink(tape);
      for (py::ssize_t i = 0; i < n; ++i) {
        const std::int64_t* row = rows.data() + i * kCmdCols;
        sink.row = i;
        const OpResult r = execute_row(row, i, sink);
        std::int64_t* out = res + i * kResultCols;
        out[0] = static_cast<std::int64_t>(r.reject);
        out[1] = r.filled;
        out[2] = r.resting;
        out[3] = r.cancelled;
        out[4] = static_cast<std::int64_t>(r.trades);
        out[5] = r.stp_triggered ? 1 : 0;
      }
      overflowed = sink.overflowed;
    }
    if (overflowed) throw std::bad_alloc();
    return py::make_tuple(results, trades_array(tape));
  }

  // ---- single-order convenience API ---------------------------------------------------------
  py::dict add_order(std::uint64_t id, Side side, std::int64_t price, std::int64_t qty,
                     OrderType type, ClientId client, std::uint64_t ts) {
    return run_single([&](TapeSink& sink) {
      return book_.add_order(lob::Order{id, price, qty, ts, client, side, type}, sink);
    });
  }
  py::dict cancel_order(std::uint64_t id) {
    return run_single([&](TapeSink&) { return book_.cancel_order(id); });
  }
  py::dict modify_order(std::uint64_t id, std::int64_t price, std::int64_t qty, std::uint64_t ts) {
    return run_single([&](TapeSink& sink) { return book_.modify_order(id, price, qty, sink, ts); });
  }

  // ---- market data ------------------------------------------------------------------------
  std::optional<std::int64_t> best_bid() { return locked([&] { return book_.best_bid(); }); }
  std::optional<std::int64_t> best_ask() { return locked([&] { return book_.best_ask(); }); }
  std::optional<std::int64_t> spread() { return locked([&] { return book_.spread(); }); }
  std::optional<std::int64_t> mid_price() { return locked([&] { return book_.mid_price(); }); }

  py::tuple l2_snapshot(std::size_t depth) {
    lob::L2Snapshot snap;
    locked([&] {
      book_.get_l2_snapshot(depth, snap);
      return 0;
    });
    const auto side_array = [](const auto& levels, std::size_t d) {
      py::array_t<std::int64_t> a({static_cast<py::ssize_t>(d), py::ssize_t{3}});
      std::int64_t* p = a.mutable_data();
      for (std::size_t i = 0; i < d; ++i) {
        *p++ = levels[i].price;
        *p++ = levels[i].qty;
        *p++ = levels[i].order_count;
      }
      return a;
    };
    return py::make_tuple(side_array(snap.bids, snap.bid_depth),
                          side_array(snap.asks, snap.ask_depth));
  }

  py::object get_order(std::uint64_t id) {
    lob::Order o;
    const bool found = locked([&] { return book_.get_order(id, o); });
    if (!found) return py::none();
    py::dict d;
    d["id"] = o.id;
    d["side"] = o.side;
    d["price"] = o.price;
    d["qty"] = o.qty;
    d["client"] = o.client;
    d["ts"] = o.ts;
    return d;
  }

  std::size_t order_count() { return locked([&] { return book_.order_count(); }); }
  std::size_t level_count() { return locked([&] { return book_.level_count(); }); }
  std::uint64_t trade_count() { return locked([&] { return book_.trade_count(); }); }
  std::tuple<bool, std::string> check_invariants() {
    const lob::InvariantReport r = locked([&] { return book_.check_invariants(); });
    return {r.ok, r.what};
  }

 private:
  static lob::BookConfig make_config(std::size_t orders, std::size_t levels, bool stp) {
    if (orders == 0 || levels == 0) throw py::value_error("capacities must be positive");
    lob::BookConfig c;
    c.max_orders = orders;
    c.max_levels = levels;
    c.self_trade_prevention = stp;
    return c;
  }

  static OpResult reject(RejectReason r) {
    OpResult o;
    o.reject = r;
    return o;
  }

  OpResult execute_row(const std::int64_t* row, py::ssize_t index, TapeSink& sink) noexcept {
    const std::int64_t cmd = row[0], id = row[1], side = row[2], type = row[3];
    const std::int64_t client = row[6];
    if (cmd < 0 || cmd > 2 || id < 0) return reject(RejectReason::InvalidCommand);
    OrderCommand c;
    c.seq = static_cast<std::uint64_t>(index);
    c.type = static_cast<CommandType>(cmd);
    c.id = static_cast<std::uint64_t>(id);
    c.price = row[4];
    c.qty = row[5];
    c.ts = static_cast<std::uint64_t>(index) + 1;
    if (c.type == CommandType::Add) {
      if (side < 0 || side > 1) return reject(RejectReason::InvalidSide);
      if (type < 0 || type > 3) return reject(RejectReason::InvalidOrderType);
      if (client < 0 || client > std::numeric_limits<ClientId>::max()) {
        return reject(RejectReason::InvalidCommand);
      }
      c.side = static_cast<Side>(side);
      c.order_type = static_cast<OrderType>(type);
      c.client = static_cast<ClientId>(client);
    }
    return book_.execute(c, sink);
  }

  template <typename F>
  auto locked(F&& f) -> decltype(f()) {
    py::gil_scoped_release release;  // release first, then lock: no lock-order inversion
    std::lock_guard<std::mutex> lock(mu_);
    return f();
  }

  template <typename F>
  py::dict run_single(F&& f) {
    std::vector<TapeEntry> tape;
    tape.reserve(16);
    OpResult r;
    bool overflowed = false;
    {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(mu_);
      TapeSink sink(tape);
      r = f(sink);
      overflowed = sink.overflowed;
    }
    if (overflowed) throw std::bad_alloc();
    return result_dict(r, tape);
  }

  std::mutex mu_;
  lob::OrderBook book_;
};

}  // namespace

PYBIND11_MODULE(lob_engine, m) {
  m.doc() = "Zero-allocation C++20 limit order book (price-time priority) with batch ingestion";

  py::enum_<Side>(m, "Side").value("Buy", Side::Buy).value("Sell", Side::Sell);
  py::enum_<OrderType>(m, "OrderType")
      .value("Limit", OrderType::Limit)
      .value("Market", OrderType::Market)
      .value("IOC", OrderType::IOC)
      .value("FOK", OrderType::FOK);
  py::enum_<CommandType>(m, "CommandType")
      .value("Add", CommandType::Add)
      .value("Cancel", CommandType::Cancel)
      .value("Modify", CommandType::Modify);
  py::enum_<RejectReason>(m, "RejectReason")
      .value("None_", RejectReason::None)
      .value("InvalidQty", RejectReason::InvalidQty)
      .value("InvalidPrice", RejectReason::InvalidPrice)
      .value("InvalidSide", RejectReason::InvalidSide)
      .value("InvalidOrderType", RejectReason::InvalidOrderType)
      .value("InvalidCommand", RejectReason::InvalidCommand)
      .value("DuplicateOrderId", RejectReason::DuplicateOrderId)
      .value("UnknownOrderId", RejectReason::UnknownOrderId)
      .value("PoolExhausted", RejectReason::PoolExhausted)
      .value("QtyOverflow", RejectReason::QtyOverflow)
      .value("ReentrantCall", RejectReason::ReentrantCall);

  m.attr("COMMAND_COLUMNS") =
      py::make_tuple("cmd", "order_id", "side", "order_type", "price", "qty", "client");
  m.attr("RESULT_COLUMNS") =
      py::make_tuple("reject", "filled", "resting", "cancelled", "trades", "stp_triggered");
  m.attr("TRADE_COLUMNS") = py::make_tuple("seq", "maker_id", "taker_id", "price", "qty",
                                           "maker_client", "taker_client", "taker_side",
                                           "batch_row");
  m.attr("MAX_L2_DEPTH") = lob::kMaxL2Depth;

  py::class_<PyOrderBook>(m, "OrderBook")
      .def(py::init<std::size_t, std::size_t, bool>(), py::arg("max_orders") = 1U << 20,
           py::arg("max_levels") = 1U << 16, py::arg("self_trade_prevention") = true)
      .def("process_batch", &PyOrderBook::process_batch, py::arg("commands"),
           "Execute an (N, 7) int64 command matrix. Returns (results (N, 6), trades (M, 9)).")
      .def("add_order", &PyOrderBook::add_order, py::arg("order_id"), py::arg("side"),
           py::arg("price"), py::arg("qty"), py::arg("order_type") = OrderType::Limit,
           py::arg("client") = 0, py::arg("ts") = 0)
      .def("cancel_order", &PyOrderBook::cancel_order, py::arg("order_id"))
      .def("modify_order", &PyOrderBook::modify_order, py::arg("order_id"), py::arg("price"),
           py::arg("qty"), py::arg("ts") = 0)
      .def("best_bid", &PyOrderBook::best_bid)
      .def("best_ask", &PyOrderBook::best_ask)
      .def("spread", &PyOrderBook::spread)
      .def("mid_price", &PyOrderBook::mid_price)
      .def("l2_snapshot", &PyOrderBook::l2_snapshot, py::arg("depth") = 10,
           "Returns (bids, asks), each an (d, 3) int64 array of [price, qty, order_count].")
      .def("get_order", &PyOrderBook::get_order, py::arg("order_id"))
      .def("check_invariants", &PyOrderBook::check_invariants)
      .def_property_readonly("order_count", &PyOrderBook::order_count)
      .def_property_readonly("level_count", &PyOrderBook::level_count)
      .def_property_readonly("trade_count", &PyOrderBook::trade_count);
}
