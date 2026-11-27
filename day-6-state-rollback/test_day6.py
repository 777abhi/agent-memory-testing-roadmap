"""Day 6 Lab Tests: Exception Handling, Transaction Limits, Idempotency & State Rollback."""

import unittest

from memlab.rollback import AccountState, TransactionalConversationAgent


class TestDay6StateRollback(unittest.TestCase):
    def test_idempotent_retry_never_double_credits_account(self) -> None:
        acct = AccountState(account_id="ACC-100", balance=500.0)
        agent = TransactionalConversationAgent(acct, per_tx_limit=250.0, daily_limit=400.0)

        first = agent.issue_provisional_credit("idem-key-01", "DSP-101", 120.0)
        retry = agent.issue_provisional_credit("idem-key-01", "DSP-101", 120.0)

        self.assertEqual(first.status, "COMMITTED")
        self.assertEqual(retry.status, "DUPLICATE_IGNORED")
        self.assertEqual(acct.balance, 620.0)
        self.assertEqual(acct.daily_credit_used, 120.0)
        self.assertEqual(acct.open_cases, ["DSP-101"])

    def test_per_transaction_and_daily_limits_are_enforced(self) -> None:
        acct = AccountState(account_id="ACC-200", balance=1000.0)
        agent = TransactionalConversationAgent(acct, per_tx_limit=200.0, daily_limit=300.0)

        over_tx = agent.issue_provisional_credit("idem-over-tx", "DSP-201", 250.0)
        self.assertEqual(over_tx.status, "REJECTED_LIMIT")
        self.assertEqual(acct.balance, 1000.0)

        ok1 = agent.issue_provisional_credit("idem-ok-1", "DSP-202", 200.0)
        self.assertEqual(ok1.status, "COMMITTED")

        over_daily = agent.issue_provisional_credit("idem-over-daily", "DSP-203", 150.0)
        self.assertEqual(over_daily.status, "REJECTED_LIMIT")
        self.assertEqual(acct.balance, 1200.0)

    def test_downstream_tool_failure_triggers_compensating_rollback(self) -> None:
        acct = AccountState(account_id="ACC-300", balance=750.0, open_cases=["DSP-EXISTING"])
        agent = TransactionalConversationAgent(acct, per_tx_limit=250.0, daily_limit=500.0)

        def broken_crm_sync(_case_id: str, _amount: float) -> None:
            raise ConnectionError("downstream_case_service_503")

        res = agent.issue_provisional_credit(
            "idem-rollback-1", "DSP-301", 150.0, notify_downstream=broken_crm_sync
        )
        self.assertEqual(res.status, "ROLLED_BACK")
        self.assertTrue(res.compensated)
        self.assertEqual(acct.balance, 750.0)
        self.assertEqual(acct.daily_credit_used, 0.0)
        self.assertEqual(acct.open_cases, ["DSP-EXISTING"])
        self.assertTrue(any("COMPENSATING_ROLLBACK:DSP-301" in e for e in acct.audit_events))

        # After rollback, retrying the same idempotency key once downstream recovers succeeds cleanly.
        recovered = agent.issue_provisional_credit("idem-rollback-1", "DSP-301", 150.0)
        self.assertEqual(recovered.status, "COMMITTED")
        self.assertEqual(acct.balance, 900.0)


if __name__ == "__main__":
    unittest.main()
