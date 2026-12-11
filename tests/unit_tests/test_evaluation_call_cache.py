"""The evaluation call cache: a repeated call is free and the budget is a hard stop."""

import asyncio

import pytest

from src.anubis.utils.evaluation.evaluation_call_cache import (
    EvaluationBudgetExceeded,
    EvaluationCallCache,
    call_key,
)


def test_call_key_depends_on_content_and_not_on_key_order():
    assert call_key({"a": 1, "b": [1, 2]}) == call_key({"b": [1, 2], "a": 1})
    assert call_key({"a": 1}) != call_key({"a": 2})


def test_a_repeated_call_is_answered_by_the_cache_and_costs_nothing(tmp_path):
    paid_calls = []

    async def paid_call():
        paid_calls.append(1)
        return {"text": "Why?"}, 0.25

    async def scenario():
        cache = EvaluationCallCache(str(tmp_path / "cache.sqlite"), budget_usd=1.0)
        first = await cache.call(kind="generation", key_payload={"p": "x"}, paid_call=paid_call)
        second = await cache.call(kind="generation", key_payload={"p": "x"}, paid_call=paid_call)
        ledger = cache.ledger()
        cache.close()
        reopened = EvaluationCallCache(str(tmp_path / "cache.sqlite"), budget_usd=1.0)
        third = await reopened.call(kind="generation", key_payload={"p": "x"}, paid_call=paid_call)
        return first, second, third, ledger, reopened.ledger()

    first, second, third, ledger, reopened_ledger = asyncio.run(scenario())
    assert first == second == third == {"text": "Why?"}
    assert len(paid_calls) == 1
    assert ledger["spent_usd"] == 0.25 and ledger["paid_call_count"] == 1
    assert ledger["cached_call_count"] == 1 and ledger["saved_by_cache_usd"] == 0.25
    assert reopened_ledger["spent_usd"] == 0.0 and reopened_ledger["cached_call_count"] == 1


def test_the_budget_stops_paid_calls_and_never_stops_cached_calls(tmp_path):
    async def paid_call():
        return {"text": "turn"}, 0.6

    async def scenario():
        cache = EvaluationCallCache(str(tmp_path / "cache.sqlite"), budget_usd=1.0)
        await cache.call(kind="generation", key_payload={"p": 1}, paid_call=paid_call)
        await cache.call(kind="generation", key_payload={"p": 2}, paid_call=paid_call)
        with pytest.raises(EvaluationBudgetExceeded):
            await cache.call(kind="generation", key_payload={"p": 3}, paid_call=paid_call)
        cached = await cache.call(kind="generation", key_payload={"p": 1}, paid_call=paid_call)
        return cached, cache.ledger()

    cached, ledger = asyncio.run(scenario())
    assert cached == {"text": "turn"}
    assert ledger["paid_call_count"] == 2 and ledger["spent_usd"] == 1.2


def test_holds_does_not_count_a_cache_hit(tmp_path):
    cache = EvaluationCallCache(str(tmp_path / "cache.sqlite"), budget_usd=1.0)
    cache.write("key", kind="generation", record={"a": 1}, cost_usd=0.1)
    assert cache.holds("key") and not cache.holds("other")
    assert cache.ledger()["cached_call_count"] == 0
