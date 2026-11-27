"""Day 6: Conversation exception handling, transaction limits, idempotency, and state rollback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class AccountState:
    account_id: str
    balance: float
    daily_credit_used: float = 0.0
    open_cases: List[str] = field(default_factory=list)
    audit_events: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class ActionResult:
    status: str  # "COMMITTED" | "DUPLICATE_IGNORED" | "REJECTED_LIMIT" | "ROLLED_BACK"
    idempotency_key: str
    message: str
    compensated: bool = False


class TransactionalConversationAgent:
    """Executes multi-step account servicing actions with limits, idempotency, and rollback."""

    def __init__(
        self,
        account: AccountState,
        per_tx_limit: float = 250.0,
        daily_limit: float = 500.0,
    ) -> None:
        self.account = account
        self.per_tx_limit = per_tx_limit
        self.daily_limit = daily_limit
        self._processed_keys: Dict[str, ActionResult] = {}

    def issue_provisional_credit(
        self,
        idempotency_key: str,
        case_id: str,
        amount: float,
        notify_downstream: Optional[Callable[[str, float], None]] = None,
    ) -> ActionResult:
        # 1. Idempotency check: safe retries never double-credit.
        if idempotency_key in self._processed_keys:
            return ActionResult(
                status="DUPLICATE_IGNORED",
                idempotency_key=idempotency_key,
                message=f"Idempotent replay ignored for key {idempotency_key}.",
                compensated=False,
            )

        # 2. Policy & transaction limit validation.
        if amount <= 0:
            raise ValueError("Credit amount must be positive")
        if amount > self.per_tx_limit:
            return ActionResult(
                status="REJECTED_LIMIT",
                idempotency_key=idempotency_key,
                message=f"Amount {amount:.2f} exceeds per-transaction limit {self.per_tx_limit:.2f}.",
            )
        if self.account.daily_credit_used + amount > self.daily_limit:
            return ActionResult(
                status="REJECTED_LIMIT",
                idempotency_key=idempotency_key,
                message=f"Amount {amount:.2f} exceeds remaining daily limit.",
            )

        # 3. Snapshot prior state before mutating ledger.
        prior_balance = self.account.balance
        prior_daily = self.account.daily_credit_used
        prior_cases = list(self.account.open_cases)

        # Step A: Apply provisional credit & open case.
        self.account.balance = round(self.account.balance + amount, 2)
        self.account.daily_credit_used = round(self.account.daily_credit_used + amount, 2)
        self.account.open_cases.append(case_id)
        self.account.audit_events.append(f"CREDIT_APPLIED:{case_id}:{amount:.2f}")

        # Step B: Downstream notification / CRM sync (may fail mid-conversation).
        try:
            if notify_downstream is not None:
                notify_downstream(case_id, amount)
        except Exception as exc:  # noqa: BLE001
            # Compensating rollback restores exact pre-transaction state.
            self.account.balance = prior_balance
            self.account.daily_credit_used = prior_daily
            self.account.open_cases = prior_cases
            self.account.audit_events.append(f"COMPENSATING_ROLLBACK:{case_id}:{exc}")
            return ActionResult(
                status="ROLLED_BACK",
                idempotency_key=idempotency_key,
                message=f"Downstream failure ({exc}); state rolled back cleanly.",
                compensated=True,
            )

        result = ActionResult(
            status="COMMITTED",
            idempotency_key=idempotency_key,
            message=f"Provisional credit of {amount:.2f} committed for {case_id}.",
            compensated=False,
        )
        self._processed_keys[idempotency_key] = result
        return result
