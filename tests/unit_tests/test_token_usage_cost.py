"""The message path's dollar cost is derived from the configured per-token rates.

``MODEL_PROMPT_COST`` / ``MODEL_COMPLETION_COST`` were declared but never read, so
every reply reached ``api_metrics.cost_usd`` as 0.
``_attach_token_usage_metadata`` now folds them into ``response_metadata["total_cost"]``.
"""

import pytest
from langchain_core.messages import AIMessage

from src.anubis.graph import _attach_token_usage_metadata
from src.anubis.utils.context import GlobalContext


def _message(input_tokens: int, output_tokens: int) -> AIMessage:
    return AIMessage(
        content="reply",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )


def _context() -> GlobalContext:
    # Non-default values: ``__post_init__`` falls back to the environment for any
    # field still at its default, and the env may carry the real rates.
    return GlobalContext(model_prompt_cost=0.000001, model_completion_cost=0.000002)


def test_total_cost_is_prompt_and_completion_tokens_at_their_rates():
    final = _message(100, 50)
    _attach_token_usage_metadata(final, [_message(300, 10), final], context=_context())
    token_usage = final.response_metadata["token_usage"]
    # A turn with no prompt cache records zero cached and zero written tokens,
    # and is then priced exactly as before: every prompt token at the full rate.
    assert token_usage == {
        "prompt_tokens": 400,
        "completion_tokens": 60,
        "total_tokens": 460,
        "cached_prompt_tokens": 0,
        "cache_write_tokens": 0,
    }
    assert final.response_metadata["total_cost"] == pytest.approx(
        400 * 0.000001 + 60 * 0.000002
    )


def test_without_a_context_no_cost_is_written():
    final = _message(100, 50)
    _attach_token_usage_metadata(final, [final])
    assert "token_usage" in final.response_metadata
    assert "total_cost" not in final.response_metadata


def test_zero_token_turn_writes_nothing():
    final = AIMessage(content="reply")
    _attach_token_usage_metadata(final, [final], context=_context())
    assert "token_usage" not in (final.response_metadata or {})
    assert "total_cost" not in (final.response_metadata or {})


def test_a_cache_write_by_the_image_model_is_priced_at_the_image_model_cache_write_cost():
    """MODEL and IMAGE_MODEL can name one model; a cache write must not be priced at zero."""
    from types import SimpleNamespace

    from src.anubis.utils.billing.metering import resolve_model_token_prices

    context = SimpleNamespace(
        image_model="gpt-6-luna",
        image_model_prompt_cost=0.0000001,
        image_model_completion_cost=0.0000005,
        image_model_cached_prompt_cost=0.00000001,
        image_model_cache_write_cost=0.000000125,
    )

    assert resolve_model_token_prices("gpt-6-luna", context) == (
        0.0000001,
        0.0000005,
        0.00000001,
        0.000000125,
    )
