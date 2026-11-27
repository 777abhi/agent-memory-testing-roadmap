"""Day 3: Episodic & semantic agent memory lifecycle, TTL eviction, and conflict resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class MemoryEntry:
    key: str
    value: str
    memory_type: str  # "episodic" | "semantic"
    confidence: float  # 0.0 to 1.0
    updated_at: float  # epoch seconds (deterministic clock)
    ttl_seconds: Optional[float] = None
    source_turn: int = 1

    def is_expired(self, now: float) -> bool:
        if self.ttl_seconds is None:
            return False
        return (now - self.updated_at) > self.ttl_seconds


@dataclass(frozen=True)
class ConflictResolutionRecord:
    key: str
    existing_value: str
    incoming_value: str
    winner_value: str
    reason: str


class AgentMemoryStore:
    """In-memory episodic + semantic memory store with TTL eviction and conflict resolution."""

    def __init__(self, recency_boost_window: float = 300.0) -> None:
        self._entries: Dict[str, MemoryEntry] = {}
        self.conflict_log: List[ConflictResolutionRecord] = []
        self.recency_boost_window = recency_boost_window

    def write(
        self,
        key: str,
        value: str,
        memory_type: str,
        confidence: float,
        now: float,
        ttl_seconds: Optional[float] = None,
        source_turn: int = 1,
    ) -> MemoryEntry:
        if memory_type not in ("episodic", "semantic"):
            raise ValueError("memory_type must be 'episodic' or 'semantic'")
        if not (0.0 <= confidence <= 1.0):
            raise ValueError("confidence must be in [0.0, 1.0]")

        incoming = MemoryEntry(
            key=key,
            value=value,
            memory_type=memory_type,
            confidence=confidence,
            updated_at=now,
            ttl_seconds=ttl_seconds,
            source_turn=source_turn,
        )

        existing = self._entries.get(key)
        if existing is None or existing.is_expired(now):
            self._entries[key] = incoming
            return incoming

        if existing.value == incoming.value:
            # Refresh timestamp and keep max confidence.
            merged = MemoryEntry(
                key=key,
                value=incoming.value,
                memory_type=incoming.memory_type,
                confidence=max(existing.confidence, incoming.confidence),
                updated_at=max(existing.updated_at, incoming.updated_at),
                ttl_seconds=incoming.ttl_seconds,
                source_turn=incoming.source_turn,
            )
            self._entries[key] = merged
            return merged

        winner, reason = self._resolve_conflict(existing, incoming)
        self._entries[key] = winner
        self.conflict_log.append(
            ConflictResolutionRecord(
                key=key,
                existing_value=existing.value,
                incoming_value=incoming.value,
                winner_value=winner.value,
                reason=reason,
            )
        )
        return winner

    def _resolve_conflict(
        self, existing: MemoryEntry, incoming: MemoryEntry
    ) -> Tuple[MemoryEntry, str]:
        age_delta = incoming.updated_at - existing.updated_at

        # High-confidence newer user confirmation supersedes older facts.
        if age_delta >= 0 and incoming.confidence >= existing.confidence:
            return incoming, "newer_equal_or_higher_confidence"

        # If incoming is much newer than recency_boost_window and reasonably confident (>= 0.70), prefer recency.
        if age_delta > self.recency_boost_window and incoming.confidence >= 0.70:
            return incoming, "recency_supersedes_stale_fact"

        # Otherwise preserve higher-confidence verified memory against noisy low-confidence rumors.
        if existing.confidence > incoming.confidence:
            return existing, "higher_confidence_retained"

        return incoming, "latest_update_applied"

    def read(self, key: str, now: float) -> Optional[MemoryEntry]:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.is_expired(now):
            del self._entries[key]
            return None
        return entry

    def update(
        self, key: str, value: str, confidence: float, now: float, source_turn: int = 1
    ) -> MemoryEntry:
        existing = self.read(key, now)
        if existing is None:
            raise KeyError(f"Memory key '{key}' does not exist or has expired")
        return self.write(
            key=key,
            value=value,
            memory_type=existing.memory_type,
            confidence=confidence,
            now=now,
            ttl_seconds=existing.ttl_seconds,
            source_turn=source_turn,
        )

    def forget(self, key: str) -> bool:
        """Explicitly erase a memory key (e.g., customer privacy/deletion request)."""
        return self._entries.pop(key, None) is not None

    def evict_expired(self, now: float) -> List[str]:
        expired_keys = [k for k, v in self._entries.items() if v.is_expired(now)]
        for k in expired_keys:
            del self._entries[k]
        return sorted(expired_keys)

    def list_by_type(self, memory_type: str, now: float) -> List[MemoryEntry]:
        self.evict_expired(now)
        return [e for e in self._entries.values() if e.memory_type == memory_type]
