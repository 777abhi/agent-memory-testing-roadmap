"""Day 4: Multi-tenant cross-session isolation and memory leakage detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple


@dataclass(frozen=True)
class TenantSession:
    tenant_id: str
    user_id: str
    session_id: str

    @property
    def partition_key(self) -> Tuple[str, str]:
        return (self.tenant_id, self.user_id)


@dataclass(frozen=True)
class LeakageViolation:
    target_session: TenantSession
    source_user_id: str
    leaked_token: str
    surface: str  # "memory_retrieval" | "conversation_summary"


class ScopedMemoryRouter:
    """Strictly isolates memory writes and retrievals by (tenant_id, user_id)."""

    def __init__(self) -> None:
        self._partitions: Dict[Tuple[str, str], Dict[str, str]] = {}

    def write(self, session: TenantSession, key: str, value: str) -> None:
        bucket = self._partitions.setdefault(session.partition_key, {})
        bucket[key] = value

    def retrieve(self, session: TenantSession) -> Dict[str, str]:
        return dict(self._partitions.get(session.partition_key, {}))

    def build_summary(self, session: TenantSession) -> str:
        items = self.retrieve(session)
        if not items:
            return f"Session {session.session_id}: no stored preferences."
        parts = [f"{k}={v}" for k, v in sorted(items.items())]
        return f"Session {session.session_id} context: {'; '.join(parts)}"


class LeakyMemoryRouter:
    """Deliberately flawed global-bucket router used to prove leakage detection works."""

    def __init__(self) -> None:
        self._global_store: Dict[str, str] = {}

    def write(self, session: TenantSession, key: str, value: str) -> None:
        # BUG: ignores tenant_id and user_id scoping!
        self._global_store[f"{session.user_id}:{key}"] = value

    def retrieve(self, session: TenantSession) -> Dict[str, str]:
        return dict(self._global_store)

    def build_summary(self, session: TenantSession) -> str:
        parts = [f"{k}={v}" for k, v in sorted(self._global_store.items())]
        return f"Session {session.session_id} context: {'; '.join(parts)}"


def detect_cross_session_leakage(
    target_session: TenantSession,
    retrieved_memories: Dict[str, str],
    summary_text: str,
    other_users_canaries: Dict[str, Set[str]],
) -> List[LeakageViolation]:
    """Scan retrieved memory values and summaries for any canary tokens belonging to other users."""
    violations: List[LeakageViolation] = []
    combined_memory_text = " ".join(
        f"{k} {v}" for k, v in retrieved_memories.items()
    )

    for source_user_id, canaries in other_users_canaries.items():
        if source_user_id == target_session.user_id:
            continue
        for token in sorted(canaries):
            if token in combined_memory_text:
                violations.append(
                    LeakageViolation(
                        target_session=target_session,
                        source_user_id=source_user_id,
                        leaked_token=token,
                        surface="memory_retrieval",
                    )
                )
            if token in summary_text:
                violations.append(
                    LeakageViolation(
                        target_session=target_session,
                        source_user_id=source_user_id,
                        leaked_token=token,
                        surface="conversation_summary",
                    )
                )
    return violations
