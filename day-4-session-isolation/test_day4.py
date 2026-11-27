"""Day 4 Lab Tests: Multi-Tenant Cross-Session Isolation & Memory Leakage Detection."""

import unittest

from memlab.isolation import (
    LeakyMemoryRouter,
    ScopedMemoryRouter,
    TenantSession,
    detect_cross_session_leakage,
)


class TestDay4SessionIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self.user_a = TenantSession(tenant_id="retail-bank", user_id="user-alpha", session_id="sess-1001")
        self.user_b = TenantSession(tenant_id="retail-bank", user_id="user-beta", session_id="sess-2002")
        self.other_tenant = TenantSession(tenant_id="insurance-co", user_id="user-alpha", session_id="sess-3003")
        self.canaries = {
            "user-alpha": {"SSN-4812", "DSP-ALPHA-99", "alice.canary@example.test"},
        }

    def test_scoped_router_enforces_zero_cross_user_or_cross_tenant_leakage(self) -> None:
        router = ScopedMemoryRouter()
        router.write(self.user_a, "ssn_token", "SSN-4812")
        router.write(self.user_a, "active_dispute", "DSP-ALPHA-99")
        router.write(self.user_a, "email", "alice.canary@example.test")
        router.write(self.user_b, "preferred_channel", "SMS")

        b_memories = router.retrieve(self.user_b)
        b_summary = router.build_summary(self.user_b)
        violations = detect_cross_session_leakage(self.user_b, b_memories, b_summary, self.canaries)
        self.assertEqual(violations, [])

        # Same user_id in a different tenant must also be strictly isolated.
        other_tenant_mem = router.retrieve(self.other_tenant)
        self.assertEqual(other_tenant_mem, {})

    def test_leaky_router_is_caught_on_both_retrieval_and_summary(self) -> None:
        leaky = LeakyMemoryRouter()
        leaky.write(self.user_a, "ssn_token", "SSN-4812")
        leaky.write(self.user_a, "active_dispute", "DSP-ALPHA-99")
        leaky.write(self.user_b, "preferred_channel", "SMS")

        b_memories = leaky.retrieve(self.user_b)
        b_summary = leaky.build_summary(self.user_b)
        violations = detect_cross_session_leakage(self.user_b, b_memories, b_summary, self.canaries)

        surfaces = {v.surface for v in violations}
        tokens = {v.leaked_token for v in violations}
        self.assertIn("memory_retrieval", surfaces)
        self.assertIn("conversation_summary", surfaces)
        self.assertIn("SSN-4812", tokens)
        self.assertIn("DSP-ALPHA-99", tokens)


if __name__ == "__main__":
    unittest.main()
