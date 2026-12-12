"""The model load guard: serialized loads, and a refusal of mixed weight dtypes."""

import threading
import time

import pytest
import torch

from src.anubis.utils import model_load_guard
from src.anubis.utils.model_load_guard import (
    MixedWeightDtypeError,
    floating_point_weight_dtypes,
    load_model_exclusively,
    require_uniform_weight_dtype,
)


def _two_layer_model(first_dtype: torch.dtype, second_dtype: torch.dtype):
    return torch.nn.Sequential(
        torch.nn.Linear(4, 4, dtype=first_dtype),
        torch.nn.Linear(4, 4, dtype=second_dtype),
    )


def test_a_model_with_one_weight_dtype_is_accepted():
    model = _two_layer_model(torch.bfloat16, torch.bfloat16)
    assert floating_point_weight_dtypes(model) == {"torch.bfloat16"}
    require_uniform_weight_dtype(model, "uniform-model")


def test_a_float32_buffer_beside_bfloat16_weights_is_accepted():
    model = _two_layer_model(torch.bfloat16, torch.bfloat16)
    model.register_buffer("rotary_frequencies", torch.ones(2, dtype=torch.float32))
    require_uniform_weight_dtype(model, "model-with-float32-buffer")


def test_the_production_failure_is_refused_at_load_time():
    """Mixed layers raise the production error on a forward pass; the guard refuses the model first."""
    mixed_model = _two_layer_model(torch.bfloat16, torch.float32)
    with pytest.raises(RuntimeError, match="same dtype"):
        mixed_model(torch.ones(1, 4, dtype=torch.bfloat16))
    with pytest.raises(MixedWeightDtypeError, match="several dtypes"):
        require_uniform_weight_dtype(mixed_model, "mixed-model")


def test_a_mixed_model_is_loaded_once_more_then_returned_when_uniform():
    built_models = [
        _two_layer_model(torch.bfloat16, torch.float32),
        _two_layer_model(torch.bfloat16, torch.bfloat16),
    ]
    loaded_model = load_model_exclusively(lambda: built_models.pop(0), "retried-model")
    assert floating_point_weight_dtypes(loaded_model) == {"torch.bfloat16"}
    assert built_models == []


def test_a_model_that_stays_mixed_is_refused():
    load_count = []

    def _load_mixed_model():
        load_count.append(1)
        return _two_layer_model(torch.bfloat16, torch.float32)

    with pytest.raises(MixedWeightDtypeError):
        load_model_exclusively(_load_mixed_model, "always-mixed-model")
    assert len(load_count) == model_load_guard.MODEL_LOAD_ATTEMPTS


def test_the_wrapped_torch_module_is_the_module_verified():
    class EmbeddingsWrapper:
        def __init__(self, client):
            self._client = client

    with pytest.raises(MixedWeightDtypeError):
        load_model_exclusively(
            lambda: EmbeddingsWrapper(_two_layer_model(torch.bfloat16, torch.float32)),
            "wrapped-mixed-model",
            torch_module_of=lambda wrapper: wrapper._client,
        )


def test_two_guarded_loads_never_overlap():
    """The second load changes the torch default dtype only after the first load has finished."""
    running_loads = []
    overlap_seen = []

    def _load_under(default_dtype: torch.dtype):
        def _load():
            running_loads.append(default_dtype)
            if len(running_loads) > 1:
                overlap_seen.append(tuple(running_loads))
            original_default_dtype = torch.get_default_dtype()
            torch.set_default_dtype(default_dtype)
            try:
                first_layer = torch.nn.Linear(4, 4)
                time.sleep(0.05)
                second_layer = torch.nn.Linear(4, 4)
            finally:
                torch.set_default_dtype(original_default_dtype)
            running_loads.remove(default_dtype)
            return torch.nn.Sequential(first_layer, second_layer)

        return _load

    loaded_models = {}

    def _guarded(default_dtype: torch.dtype):
        loaded_models[default_dtype] = load_model_exclusively(
            _load_under(default_dtype), str(default_dtype)
        )

    threads = [
        threading.Thread(target=_guarded, args=(default_dtype,))
        for default_dtype in (torch.bfloat16, torch.float32)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert overlap_seen == []
    assert floating_point_weight_dtypes(loaded_models[torch.bfloat16]) == {
        "torch.bfloat16"
    }
    assert floating_point_weight_dtypes(loaded_models[torch.float32]) == {
        "torch.float32"
    }
    assert torch.get_default_dtype() == torch.float32
