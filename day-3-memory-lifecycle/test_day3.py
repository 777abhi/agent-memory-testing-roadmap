"""Day 3 Lab Tests: Episodic & Semantic Memory Lifecycle, TTL Eviction & Conflict Resolution."""

import unittest

from memlab.memory_store import AgentMemoryStore


class TestDay3MemoryLifecycle(unittest.TestCase):
    def test_write_read_update_and_forget_lifecycle(self) -> None:
        store = AgentMemoryStore()
        store.write("preferred_channel", "email", "semantic", confidence=0.9, now=1000.0)
        entry = store.read("preferred_channel", now=1005.0)
        self.assertIsNotNone(entry)
        assert entry is not None
        self.assertEqual(entry.value, "email")

        store.update("preferred_channel", "sms", confidence=0.95, now=1010.0, source_turn=3)
        updated = store.read("preferred_channel", now=1012.0)
        assert updated is not None
        self.assertEqual(updated.value, "sms")

        # Right-to-be-forgotten erasure leaves zero residual memory.
        self.assertTrue(store.forget("preferred_channel"))
        self.assertIsNone(store.read("preferred_channel", now=1015.0))
        self.assertFalse(store.forget("preferred_channel"))

    def test_ttl_eviction_removes_stale_episodic_memory_only(self) -> None:
        store = AgentMemoryStore()
        store.write("otp_verified", "true", "episodic", confidence=1.0, now=2000.0, ttl_seconds=120.0)
        store.write("account_tier", "Premier", "semantic", confidence=0.99, now=2000.0, ttl_seconds=None)

        # Within TTL: both present.
        self.assertIsNotNone(store.read("otp_verified", now=2100.0))
        self.assertEqual(len(store.list_by_type("episodic", now=2100.0)), 1)

        # Past TTL: episodic OTP verification evicted, semantic tier retained.
        evicted = store.evict_expired(now=2200.0)
        self.assertEqual(evicted, ["otp_verified"])
        self.assertIsNone(store.read("otp_verified", now=2200.0))
        tier = store.read("account_tier", now=2200.0)
        self.assertIsNotNone(tier)
        assert tier is not None
        self.assertEqual(tier.value, "Premier")

    def test_conflict_resolution_prefers_high_confidence_or_fresh_confirmed_fact(self) -> None:
        store = AgentMemoryStore(recency_boost_window=300.0)
        store.write("mailing_city", "Chicago", "semantic", confidence=0.95, now=1000.0)

        # Low-confidence noisy mention shortly after should NOT overwrite verified fact.
        store.write("mailing_city", "Austin", "semantic", confidence=0.50, now=1060.0)
        current = store.read("mailing_city", now=1061.0)
        assert current is not None
        self.assertEqual(current.value, "Chicago")
        self.assertEqual(store.conflict_log[-1].reason, "higher_confidence_retained")

        # Much newer reasonably confident confirmation supersedes stale memory.
        store.write("mailing_city", "Seattle", "semantic", confidence=0.85, now=2000.0)
        current = store.read("mailing_city", now=2001.0)
        assert current is not None
        self.assertEqual(current.value, "Seattle")
        self.assertEqual(store.conflict_log[-1].reason, "recency_supersedes_stale_fact")


if __name__ == "__main__":
    unittest.main()
