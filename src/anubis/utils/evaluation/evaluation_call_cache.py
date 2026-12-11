"""A content-addressed cache of evaluation model calls, with a spending cap.

Evaluating a prompt change means asking a model the same questions again. A
call whose model, prompt, messages, sampling settings and sample index are all
unchanged has already been paid for once, so the cache answers the call from
disk and the second evaluation of an unchanged variant costs nothing.

The cache also keeps the ledger of one run: every paid call adds the price of
the call to ``spent_usd``, and a call that would be paid after ``spent_usd``
has reached the budget raises ``EvaluationBudgetExceeded`` instead of calling
a model. A run can therefore never spend more than the budget plus the price
of the calls already in flight when the budget was reached.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable, Dict, Tuple


class EvaluationBudgetExceeded(RuntimeError):
    """Raised when a paid call is requested after the budget is spent."""


def call_key(payload: Dict[str, Any]) -> str:
    """Return the cache key of one call: the hash of the call's whole content."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class EvaluationCallCache:
    """SQLite cache of model call records, plus the spending ledger of one run."""

    def __init__(self, cache_path: str, *, budget_usd: float) -> None:
        directory = os.path.dirname(os.path.abspath(cache_path))
        os.makedirs(directory, exist_ok=True)
        self._connection = sqlite3.connect(cache_path)
        self._connection.execute(
            "create table if not exists evaluation_calls ("
            "call_key text primary key, kind text not null, created_at text not null, "
            "cost_usd real not null, record text not null)"
        )
        self._connection.commit()
        self.budget_usd = float(budget_usd)
        self.spent_usd = 0.0
        self.paid_call_count = 0
        self.cached_call_count = 0
        self.saved_usd = 0.0

    def close(self) -> None:
        self._connection.close()

    def read(self, key: str) -> Dict[str, Any] | None:
        row = self._connection.execute(
            "select record, cost_usd from evaluation_calls where call_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        self.cached_call_count += 1
        self.saved_usd += float(row[1])
        record: Dict[str, Any] = json.loads(row[0])
        return record

    def holds(self, key: str) -> bool:
        """Whether the cache holds ``key``, without counting a cache hit."""
        row = self._connection.execute(
            "select 1 from evaluation_calls where call_key = ?", (key,)
        ).fetchone()
        return row is not None

    def write(self, key: str, *, kind: str, record: Dict[str, Any], cost_usd: float) -> None:
        self._connection.execute(
            "insert or replace into evaluation_calls values (?, ?, ?, ?, ?)",
            (
                key,
                kind,
                datetime.now(tz=UTC).isoformat(),
                float(cost_usd),
                json.dumps(record, ensure_ascii=False, default=str),
            ),
        )
        self._connection.commit()

    def require_budget(self) -> None:
        if self.spent_usd >= self.budget_usd:
            raise EvaluationBudgetExceeded(
                f"The evaluation budget of ${self.budget_usd:.2f} is spent "
                f"(${self.spent_usd:.4f} over {self.paid_call_count} paid calls)."
            )

    def record_paid_call(self, cost_usd: float) -> None:
        self.spent_usd += float(cost_usd)
        self.paid_call_count += 1

    async def call(
        self,
        *,
        kind: str,
        key_payload: Dict[str, Any],
        paid_call: Callable[[], Awaitable[Tuple[Dict[str, Any], float]]],
    ) -> Dict[str, Any]:
        """Return the record of one call, from the cache or from ``paid_call``.

        ``paid_call`` calls the model and returns the record to keep and the
        price of the call in United States dollars. ``paid_call`` runs only on
        a cache miss, and only while the budget is not spent.
        """
        key = call_key({"kind": kind, **key_payload})
        cached_record = self.read(key)
        if cached_record is not None:
            return cached_record
        self.require_budget()
        record, cost_usd = await paid_call()
        self.record_paid_call(cost_usd)
        self.write(key, kind=kind, record=record, cost_usd=cost_usd)
        return record

    def ledger(self) -> Dict[str, Any]:
        return {
            "budget_usd": self.budget_usd,
            "spent_usd": round(self.spent_usd, 6),
            "paid_call_count": self.paid_call_count,
            "cached_call_count": self.cached_call_count,
            "saved_by_cache_usd": round(self.saved_usd, 6),
        }
