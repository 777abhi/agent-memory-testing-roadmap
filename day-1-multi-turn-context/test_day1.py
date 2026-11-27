"""Day 1 Lab Tests: Multi-Turn Context Retention, Sliding Window & Compaction Fidelity."""

import unittest

from memlab.context import ConversationHarness


class TestDay1MultiTurnContext(unittest.TestCase):
    def test_long_horizon_fact_recall_across_12_turns(self) -> None:
        harness = ConversationHarness(max_window_turns=4, preserve_facts=True)
        harness.add_turn(
            "user",
            "Hello, I am a Premier account holder calling about dispute DSP-9012.",
            {"account_tier": "Premier", "dispute_id": "DSP-9012"},
        )
        harness.add_turn("assistant", "I can help with dispute DSP-9012. What amount is disputed?")
        harness.add_turn("user", "The merchant charged $218.50 twice.", {"disputed_amount": "218.50"})
        harness.add_turn("assistant", "Thank you. Let me verify your billing cycle.")

        for i in range(5, 11):
            role = "user" if i % 2 == 1 else "assistant"
            harness.add_turn(role, f"Intermediate servicing turn {i} discussing receipt upload.")

        harness.add_turn("user", "Please send case updates via SMS.", {"preferred_channel": "SMS"})
        harness.add_turn("assistant", "Confirmed, SMS updates are enabled for dispute DSP-9012.")

        self.assertGreaterEqual(harness.compaction_count, 6)
        self.assertEqual(len(harness.active_window), 4)

        report = harness.evaluate_recall(
            {
                "account_tier": "Premier",
                "dispute_id": "DSP-9012",
                "disputed_amount": "218.50",
                "preferred_channel": "SMS",
            }
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.recall_rate, 1.0)
        self.assertEqual(report.missing_keys, [])
        self.assertIn("dispute_id=DSP-9012", harness.compacted_summary)

    def test_lossy_compaction_is_caught_by_recall_gate(self) -> None:
        harness = ConversationHarness(max_window_turns=3, preserve_facts=False)
        harness.add_turn("user", "My claim ID is CLM-4410.", {"claim_id": "CLM-4410"})
        harness.add_turn("assistant", "Got it, reviewing CLM-4410.")
        harness.add_turn("user", "Also check my billing zip 10001.", {"billing_zip": "10001"})
        harness.add_turn("assistant", "Checking billing zip.")
        harness.add_turn("user", "Any update on the timeline?")

        report = harness.evaluate_recall({"claim_id": "CLM-4410", "billing_zip": "10001"})
        self.assertFalse(report.passed)
        self.assertIn("claim_id", report.missing_keys)

    def test_later_turn_updates_override_earlier_fact_cleanly(self) -> None:
        harness = ConversationHarness(max_window_turns=3, preserve_facts=True)
        harness.add_turn("user", "Contact me by email.", {"preferred_channel": "email"})
        harness.add_turn("assistant", "Noted.")
        harness.add_turn("user", "Actually switch to SMS.", {"preferred_channel": "SMS"})
        harness.add_turn("assistant", "Updated to SMS.")
        harness.add_turn("user", "Thanks!")

        report = harness.evaluate_recall({"preferred_channel": "SMS"})
        self.assertTrue(report.passed)
        self.assertEqual(report.mismatched_keys, {})


if __name__ == "__main__":
    unittest.main()
