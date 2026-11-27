"""Day 1: Multi-turn conversation harness, sliding window, and compaction fidelity."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Turn:
    turn_index: int
    role: str  # "user" | "assistant" | "system"
    content: str
    facts: Dict[str, str] = field(default_factory=dict)


@dataclass
class CompactionResult:
    summary_text: str
    pinned_facts: Dict[str, str]
    compacted_turn_count: int
    retained_turns: List[Turn]


@dataclass
class RecallReport:
    expected_count: int
    recalled_count: int
    recall_rate: float
    missing_keys: List[str]
    mismatched_keys: Dict[str, Tuple[str, str]]
    passed: bool


class ConversationHarness:
    """Manages multi-turn state with sliding-window truncation and fact-preserving compaction."""

    def __init__(self, max_window_turns: int = 6, preserve_facts: bool = True) -> None:
        if max_window_turns < 2:
            raise ValueError("max_window_turns must be at least 2")
        self.max_window_turns = max_window_turns
        self.preserve_facts = preserve_facts
        self.all_turns: List[Turn] = []
        self.active_window: List[Turn] = []
        self.compacted_summary: str = ""
        self.pinned_facts: Dict[str, str] = {}
        self.compaction_count: int = 0

    def add_turn(self, role: str, content: str, facts: Optional[Dict[str, str]] = None) -> Turn:
        turn = Turn(
            turn_index=len(self.all_turns) + 1,
            role=role,
            content=content,
            facts=dict(facts or {}),
        )
        self.all_turns.append(turn)
        self.active_window.append(turn)

        if len(self.active_window) > self.max_window_turns:
            self._compact_overflow()

        return turn

    def _compact_overflow(self) -> CompactionResult:
        overflow_count = len(self.active_window) - self.max_window_turns
        evicted = self.active_window[:overflow_count]
        self.active_window = self.active_window[overflow_count:]
        self.compaction_count += 1

        if self.preserve_facts:
            for turn in evicted:
                for key, value in turn.facts.items():
                    self.pinned_facts[key] = value
            fact_pairs = [f"{k}={v}" for k, v in sorted(self.pinned_facts.items())]
            self.compacted_summary = (
                f"Compacted {len(self.all_turns) - len(self.active_window)} earlier turns. "
                f"Verified facts: {'; '.join(fact_pairs)}."
            )
        else:
            # Lossy summarization that drops structured facts from evicted turns.
            snippets = [t.content[:32] for t in evicted]
            self.compacted_summary = f"Earlier chat covered: {' | '.join(snippets)}"

        return CompactionResult(
            summary_text=self.compacted_summary,
            pinned_facts=dict(self.pinned_facts),
            compacted_turn_count=len(evicted),
            retained_turns=list(self.active_window),
        )

    def current_known_facts(self) -> Dict[str, str]:
        """Reconstruct facts accessible from compacted summary + active sliding window."""
        known = dict(self.pinned_facts)
        for turn in self.active_window:
            for key, value in turn.facts.items():
                known[key] = value
        return known

    def evaluate_recall(
        self, expected_facts: Dict[str, str], min_recall_rate: float = 1.0
    ) -> RecallReport:
        known = self.current_known_facts()
        missing: List[str] = []
        mismatched: Dict[str, Tuple[str, str]] = {}
        recalled = 0

        for key, expected_val in expected_facts.items():
            if key not in known:
                missing.append(key)
            elif known[key] != expected_val:
                mismatched[key] = (expected_val, known[key])
            else:
                recalled += 1

        total = len(expected_facts)
        rate = round(recalled / total, 4) if total > 0 else 1.0
        return RecallReport(
            expected_count=total,
            recalled_count=recalled,
            recall_rate=rate,
            missing_keys=missing,
            mismatched_keys=mismatched,
            passed=(rate >= min_recall_rate and not mismatched),
        )
