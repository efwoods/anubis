"""``init_model`` must not send a sampling parameter the model rejects.

gpt-5.6-luna answers every request carrying ``top_p`` with HTTP 400, which
silently broke the baseline retrain (every generation call failed) and would
break every avatar reply the moment MODEL pointed at luna. gpt-6-luna rejects
``top_p`` the same way and also rejects ``temperature=0.1``, so ``temperature``
is never sent to any model.
"""

import pytest

from src.anubis.utils.model import (
    REASONING_EFFORT_NONE_MODEL_PREFIXES,
    TOP_P_UNSUPPORTED_MODEL_PREFIXES,
    openai_sampling_parameters,
)


@pytest.mark.parametrize(
    "model_name",
    ["gpt-5.4-nano", "gpt-5-nano", "gpt-5.6-luna", "gpt-6-luna", None, "  "],
)
def test_temperature_is_never_sent(model_name):
    assert "temperature" not in openai_sampling_parameters(model_name)


def test_models_that_accept_top_p_keep_top_p():
    assert openai_sampling_parameters("gpt-5.4-nano") == {"top_p": 0.1}
    assert openai_sampling_parameters("gpt-5-nano") == {"top_p": 0.1}


@pytest.mark.parametrize("luna_model_prefix", ["gpt-5.6-luna", "gpt-6-luna"])
def test_luna_receives_reasoning_off_and_no_top_p(luna_model_prefix):
    """Luna rejects top_p outright and rejects tool-bound calls unless reasoning is off."""
    assert luna_model_prefix in TOP_P_UNSUPPORTED_MODEL_PREFIXES
    assert luna_model_prefix in REASONING_EFFORT_NONE_MODEL_PREFIXES
    expected = {"reasoning_effort": "none"}
    assert openai_sampling_parameters(luna_model_prefix) == expected
    # Prefix match so a point release stays covered.
    assert openai_sampling_parameters(f"{luna_model_prefix}-2026-09-01") == expected


def test_unset_model_name_keeps_top_p():
    assert openai_sampling_parameters(None) == {"top_p": 0.1}
    assert openai_sampling_parameters("  ") == {"top_p": 0.1}
