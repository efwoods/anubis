"""``init_model`` must send each model only the sampling parameters the model accepts.

Luna models answer every request carrying ``top_p`` with HTTP 400, which
silently broke the baseline retrain (every generation call failed) and would
break every avatar reply the moment MODEL pointed at a luna model.
``temperature`` is not sent to any model since the gpt-6-luna upgrade of
2026-11-28.
"""

from src.anubis.utils.model import (
    REASONING_EFFORT_NONE_MODEL_PREFIXES,
    TOP_P_UNSUPPORTED_MODEL_PREFIXES,
    openai_sampling_parameters,
)


def test_models_that_accept_top_p_receive_top_p_and_no_temperature():
    assert openai_sampling_parameters("gpt-5.4-nano") == {"top_p": 0.1}
    assert openai_sampling_parameters("gpt-5-nano") == {"top_p": 0.1}


def test_luna_receives_reasoning_off_and_neither_temperature_nor_top_p():
    """Luna rejects top_p outright and rejects tool-bound calls unless reasoning is off."""
    assert "gpt-6-luna" in TOP_P_UNSUPPORTED_MODEL_PREFIXES
    assert "gpt-6-luna" in REASONING_EFFORT_NONE_MODEL_PREFIXES
    expected = {"reasoning_effort": "none"}
    assert openai_sampling_parameters("gpt-6-luna") == expected
    # Prefix match so a point release stays covered.
    assert openai_sampling_parameters("gpt-6-luna-2026-09-01") == expected


def test_no_model_receives_temperature():
    for model_name in ("gpt-6-luna", "gpt-5-nano", None, "  "):
        assert "temperature" not in openai_sampling_parameters(model_name)


def test_unset_model_name_falls_back_to_top_p_only():
    assert openai_sampling_parameters(None) == {"top_p": 0.1}
    assert openai_sampling_parameters("  ") == {"top_p": 0.1}
