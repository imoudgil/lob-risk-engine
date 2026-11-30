// Adversarial regression tests (populated by the self-audit pass).
#include <gtest/gtest.h>

#include "book_harness.hpp"

namespace lob {
namespace {
TEST(Adversarial, HarnessCompiles) { testing::BookHarness h; EXPECT_EQ(h.book.order_count(), 0U); }
}  // namespace
}  // namespace lob
