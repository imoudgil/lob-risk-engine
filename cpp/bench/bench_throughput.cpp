// Release benchmark: single-thread matching throughput + per-operation latency distribution, and
// dual-thread SPSC pipeline throughput + end-to-end latency. Prints Markdown tables.
//
//   bench_throughput [--messages=N] [--warmup=N] [--seed=N]
//   (LOB_BENCH_MESSAGES overrides the default message count, e.g. for CI smoke runs.)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#include "cycle_clock.hpp"
#include "lob/engine_pipeline.hpp"
#include "lob/order_book.hpp"
#include "workload.hpp"

namespace {

using lob::testing::CycleClock;
using Clock = std::chrono::steady_clock;

struct Args {
  std::size_t messages = 10'000'000;
  std::size_t warmup = 1'000'000;
  std::uint64_t seed = 42;
};

Args parse(int argc, char** argv) {
  Args a;
  if (const char* env = std::getenv("LOB_BENCH_MESSAGES")) {
    a.messages = std::strtoull(env, nullptr, 10);
    a.warmup = std::min(a.warmup, a.messages / 10 + 1);
  }
  for (int i = 1; i < argc; ++i) {
    const std::string s = argv[i];
    const auto eq = s.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = s.substr(0, eq);
    const std::uint64_t v = std::strtoull(s.c_str() + eq + 1, nullptr, 10);
    if (key == "--messages") a.messages = v;
    if (key == "--warmup") a.warmup = v;
    if (key == "--seed") a.seed = v;
  }
  return a;
}

std::string cpu_name() {
#if defined(__APPLE__)
  char buf[256] = {};
  std::size_t len = sizeof(buf);
  if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0) return buf;
#elif defined(__linux__)
  if (FILE* f = std::fopen("/proc/cpuinfo", "r")) {
    char line[512];
    while (std::fgets(line, static_cast<int>(sizeof(line)), f) != nullptr) {
      if (std::strncmp(line, "model name", 10) == 0) {
        std::fclose(f);
        std::string s = line;
        s = s.substr(s.find(':') + 2);
        s.erase(s.find_last_not_of("\r\n") + 1);
        return s;
      }
    }
    std::fclose(f);
  }
#endif
  return "unknown";
}

void prefer_performance_core() {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

lob::BookConfig bench_book() {
  lob::BookConfig c;
  c.max_orders = 1U << 20;
  c.max_levels = 1U << 14;
  return c;
}

struct Percentiles {
  double p50, p95, p99, p999, max, mean;
};

Percentiles summarize(std::vector<std::uint32_t>& ticks) {
  std::sort(ticks.begin(), ticks.end());
  const auto at = [&](double q) {
    const auto idx = static_cast<std::size_t>(std::ceil(q * static_cast<double>(ticks.size()))) - 1;
    return CycleClock::to_ns(ticks[std::min(idx, ticks.size() - 1)]);
  };
  long double sum = 0;
  for (const std::uint32_t t : ticks) sum += t;
  return Percentiles{at(0.50),
                     at(0.95),
                     at(0.99),
                     at(0.999),
                     CycleClock::to_ns(ticks.back()),
                     static_cast<double>(sum / static_cast<long double>(ticks.size())) *
                         CycleClock::ns_per_tick()};
}

class CountingSink final : public lob::TradeSink {
 public:
  void on_trade(const lob::Trade& t) noexcept override {
    ++trades;
    volume += t.qty;
  }
  std::uint64_t trades = 0;
  std::int64_t volume = 0;
};

struct BookRun {
  double seconds = 0;
  std::uint64_t trades = 0;
  std::uint64_t rejects = 0;
  std::size_t resting = 0;
  std::size_t levels = 0;
};

BookRun book_throughput(const std::vector<lob::OrderCommand>& cmds, std::size_t warmup) {
  auto book = std::make_unique<lob::OrderBook>(bench_book());
  CountingSink sink;
  for (std::size_t i = 0; i < warmup; ++i) (void)book->execute(cmds[i], sink);
  sink.trades = 0;
  BookRun run;
  const auto t0 = Clock::now();
  for (std::size_t i = warmup; i < cmds.size(); ++i) {
    run.rejects += book->execute(cmds[i], sink).accepted() ? 0U : 1U;
  }
  const auto t1 = Clock::now();
  run.seconds = std::chrono::duration<double>(t1 - t0).count();
  run.trades = sink.trades;
  run.resting = book->order_count();
  run.levels = book->level_count();
  if (!book->check_invariants().ok) std::fprintf(stderr, "invariant failure!\n");
  return run;
}

Percentiles book_latency(const std::vector<lob::OrderCommand>& cmds, std::size_t warmup,
                         std::vector<std::uint32_t>& samples) {
  auto book = std::make_unique<lob::OrderBook>(bench_book());
  CountingSink sink;
  for (std::size_t i = 0; i < warmup; ++i) (void)book->execute(cmds[i], sink);
  samples.resize(cmds.size() - warmup);
  for (std::size_t i = warmup; i < cmds.size(); ++i) {
    const std::uint64_t a = CycleClock::now();
    (void)book->execute(cmds[i], sink);
    const std::uint64_t b = CycleClock::now();
    samples[i - warmup] = static_cast<std::uint32_t>(b - a);
  }
  return summarize(samples);
}

struct TimerInfo {
  double overhead_ns;     // mean cost of a back-to-back read pair
  double granularity_ns;  // modal step between consecutive distinct counter values
};

TimerInfo timer_info() {
  std::vector<std::uint32_t> s(1'000'000);
  for (auto& x : s) {
    const std::uint64_t a = CycleClock::now();
    const std::uint64_t b = CycleClock::now();
    x = static_cast<std::uint32_t>(b - a);
  }
  // Step histogram: Apple silicon exposes a 24 MHz timer scaled to 1 GHz, so the counter moves
  // in ~41.7 ns steps even though one tick nominally equals 1 ns.
  std::vector<std::uint32_t> hist(4096, 0);
  std::uint64_t prev = CycleClock::now();
  for (int i = 0; i < 2'000'000; ++i) {
    const std::uint64_t t = CycleClock::now();
    if (t != prev) {
      if (t - prev < hist.size()) ++hist[t - prev];
      prev = t;
    }
  }
  const auto mode = static_cast<std::uint64_t>(
      std::max_element(hist.begin() + 1, hist.end()) - hist.begin());
  return TimerInfo{summarize(s).mean, CycleClock::to_ns(mode)};
}

struct PipeRun {
  double seconds = 0;
  std::uint64_t trades = 0;
  Percentiles lat{};
};

// One gateway thread (this thread) submits commands and drains events; the matching thread is
// owned by EnginePipeline. At most `window` commands are in flight; latency = submit -> report.
PipeRun pipeline_run(const std::vector<lob::OrderCommand>& cmds, std::size_t begin,
                     std::size_t warmup, std::size_t count, std::size_t window,
                     std::vector<std::uint32_t>& samples) {
  lob::PipelineConfig pc;
  pc.book = bench_book();
  pc.inbound_capacity = 1U << 14;
  pc.outbound_capacity = 1U << 16;
  lob::EnginePipeline pipe(pc);
  pipe.start();
  std::vector<lob::ExecEvent> events(1024);
  PipeRun run;
  samples.resize(count);
  const auto drive = [&](std::size_t first, std::size_t last, bool record) {
    std::size_t submitted = first;
    std::size_t completed = first;
    while (completed < last) {
      while (submitted < last && submitted - completed < window) {
        lob::OrderCommand c = cmds[submitted];
        c.ts = CycleClock::now();
        if (!pipe.try_submit(c)) break;
        ++submitted;
      }
      const std::size_t k = pipe.poll_batch(events);
      if (k == 0) continue;
      const std::uint64_t now = CycleClock::now();
      for (std::size_t i = 0; i < k; ++i) {
        const lob::ExecEvent& e = events[i];
        if (e.type == lob::ExecType::Trade) {
          if (record) ++run.trades;
          continue;
        }
        if (record) samples[completed - first] = static_cast<std::uint32_t>(now - e.ts);
        ++completed;
      }
    }
  };
  drive(begin, begin + warmup, false);
  const auto t0 = Clock::now();
  drive(begin + warmup, begin + warmup + count, true);
  const auto t1 = Clock::now();
  pipe.stop();
  run.seconds = std::chrono::duration<double>(t1 - t0).count();
  run.lat = summarize(samples);
  return run;
}

std::string with_commas(double v) {
  std::string s = std::to_string(static_cast<long long>(std::llround(v)));
  for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<std::size_t>(i), ",");
  return s;
}

void print_latency_row(const char* name, const Percentiles& p) {
  std::printf("| %s | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f |\n", name, p.p50, p.p95, p.p99,
              p.p999, p.max, p.mean);
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse(argc, argv);
  if (args.messages == 0) {
    std::fprintf(stderr, "--messages must be > 0\n");
    return 2;
  }
  prefer_performance_core();
  const std::size_t total = args.warmup + args.messages;
  std::fprintf(stderr, "generating %zu commands...\n", total);
  std::vector<lob::OrderCommand> cmds(total);
  {
    lob::testing::WorkloadConfig wc;
    wc.seed = args.seed;
    lob::testing::WorkloadGenerator gen(wc);
    gen.fill(cmds);
  }
  std::size_t mix[4] = {};
  for (std::size_t i = args.warmup; i < total; ++i) {
    const auto& c = cmds[i];
    const std::size_t k = c.type == lob::CommandType::Add
                              ? (c.order_type == lob::OrderType::Limit ? 0U : 1U)
                              : (c.type == lob::CommandType::Cancel ? 2U : 3U);
    ++mix[k];
  }

  std::fprintf(stderr, "single-thread throughput...\n");
  const BookRun tp = book_throughput(cmds, args.warmup);
  std::fprintf(stderr, "single-thread latency...\n");
  std::vector<std::uint32_t> samples;
  const Percentiles book_lat = book_latency(cmds, args.warmup, samples);
  const TimerInfo timer = timer_info();
  constexpr std::size_t kWindows[] = {4096, 64, 1};
  PipeRun pipes[3];
  for (std::size_t w = 0; w < 3; ++w) {
    std::fprintf(stderr, "pipeline (window=%zu)...\n", kWindows[w]);
    pipes[w] = pipeline_run(cmds, 0, args.warmup, args.messages, kWindows[w], samples);
  }

  const double pct = 100.0 / static_cast<double>(args.messages);
  std::printf("## Benchmark results\n\n");
  std::printf("| Environment | |\n|---|---|\n");
  std::printf("| CPU | %s (%u hardware threads) |\n", cpu_name().c_str(),
              std::thread::hardware_concurrency());
  std::printf("| Compiler | %s |\n", __VERSION__);
#if defined(NDEBUG)
  std::printf("| Build | Release `-O3 -DNDEBUG` |\n");
#else
  std::printf("| Build | **assertions enabled - not a release build** |\n");
#endif
  std::printf("| Timer | `%s`, %.2f ns/tick, **~%.0f ns resolution**, %.1f ns mean read-pair "
              "overhead (included in latencies) |\n",
#if defined(__aarch64__)
              "cntvct_el0",
#elif defined(__x86_64__) || defined(__i386__)
              "rdtsc",
#else
              "steady_clock",
#endif
              CycleClock::ns_per_tick(), timer.granularity_ns, timer.overhead_ns);
  std::printf("| Workload | %s msgs after %s warm-up: %.1f%% limit, %.1f%% IOC/FOK/market, "
              "%.1f%% cancel, %.1f%% modify |\n\n",
              with_commas(static_cast<double>(args.messages)).c_str(),
              with_commas(static_cast<double>(args.warmup)).c_str(),
              static_cast<double>(mix[0]) * pct, static_cast<double>(mix[1]) * pct,
              static_cast<double>(mix[2]) * pct, static_cast<double>(mix[3]) * pct);

  std::printf("### Throughput\n\n");
  std::printf("| Scenario | Messages | Trades | Wall time (s) | Throughput (msgs/s) | ns/msg |\n");
  std::printf("|---|---:|---:|---:|---:|---:|\n");
  std::printf("| Single-thread `OrderBook::execute` | %s | %s | %.3f | %s | %.1f |\n",
              with_commas(static_cast<double>(args.messages)).c_str(),
              with_commas(static_cast<double>(tp.trades)).c_str(), tp.seconds,
              with_commas(static_cast<double>(args.messages) / tp.seconds).c_str(),
              tp.seconds * 1e9 / static_cast<double>(args.messages));
  for (std::size_t w = 0; w < 3; ++w) {
    std::printf("| Dual-thread SPSC pipeline (in-flight window %zu) | %s | %s | %.3f | %s | %.1f |\n",
                kWindows[w], with_commas(static_cast<double>(args.messages)).c_str(),
                with_commas(static_cast<double>(pipes[w].trades)).c_str(), pipes[w].seconds,
                with_commas(static_cast<double>(args.messages) / pipes[w].seconds).c_str(),
                pipes[w].seconds * 1e9 / static_cast<double>(args.messages));
  }
  std::printf("\n");

  std::printf("### Latency (nanoseconds)\n\n");
  std::printf("| Scenario | p50 | p95 | p99 | p99.9 | max | mean |\n");
  std::printf("|---|---:|---:|---:|---:|---:|---:|\n");
  print_latency_row("`OrderBook::execute` (single thread, per op)", book_lat);
  for (std::size_t w = 0; w < 3; ++w) {
    char name[128];
    std::snprintf(name, sizeof(name), "Pipeline submit->report, in-flight window %zu%s",
                  kWindows[w], kWindows[w] == 1 ? " (round trip)" : "");
    print_latency_row(name, pipes[w].lat);
  }
  std::printf("\nEnd state: %zu resting orders across %zu price levels; %zu rejects "
              "in the measured window (intentional unknown-id cancels/modifies).\n",
              tp.resting, tp.levels, static_cast<std::size_t>(tp.rejects));
  return 0;
}
