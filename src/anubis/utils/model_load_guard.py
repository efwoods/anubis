"""Serialize every model load in the process, and verify the loaded weights.

``transformers`` builds a model inside ``local_torch_dtype``
(``transformers/modeling_utils.py``), which calls ``torch.set_default_dtype``.
The default dtype of ``torch`` is one setting for the whole process, not one
setting per thread. When two threads load two models at the same moment, the
second load changes the default dtype while the first model is half built: the
layers built before the change carry one dtype and the layers built after the
change carry another dtype. The half-built model loads without any error and
then fails on every forward pass.

On 2026-12-12 the production API loaded the Go Emotions pipeline (float32) on a
worker thread while the main thread loaded the embedding model of
``app.state.store`` (``microsoft/harrier-oss-v1-270m``, bfloat16 weights). The
embedding model of ``app.state.store`` came out with mixed layers, and every
store search that embeds a query raised ``expected m1 and m2 to have the same
dtype, but got: c10::BFloat16 != float`` until the next restart:
``POST /message`` answered 422 and ``calibrate_ground_truth`` refused to run.

Every model load in Anubis code therefore runs under ``MODEL_LOAD_LOCK``
(``load_model_exclusively``), and ``require_uniform_weight_dtype`` refuses a
model whose weights carry more than one floating-point dtype, so a mixed model
fails at load time with a clear message instead of failing on every request.
A new model load must go through ``load_model_exclusively``.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Re-entrant, so a loader that itself calls another guarded loader does not block.
MODEL_LOAD_LOCK = threading.RLock()

# One retry: a load outside Anubis code (the LangGraph platform store, a library
# thread) can still overlap a guarded load once.
MODEL_LOAD_ATTEMPTS = 2


class MixedWeightDtypeError(RuntimeError):
    """A loaded model carries weights in more than one floating-point dtype."""


def floating_point_weight_dtypes(model: Any) -> set[str]:
    """Return the names of the floating-point dtypes of the weights of ``model``.

    ``model`` is a ``torch.nn.Module`` or any object exposing ``parameters()``.
    An object without ``parameters()`` yields an empty set. Buffers are not
    read: the rotary-frequency buffers of the embedding model are float32 by
    design while the weights are bfloat16.
    """
    read_parameters = getattr(model, "parameters", None)
    if read_parameters is None:
        return set()
    return {
        str(parameter.dtype)
        for parameter in read_parameters()
        if parameter.is_floating_point()
    }


def require_uniform_weight_dtype(model: Any, model_name: str) -> None:
    """Raise ``MixedWeightDtypeError`` when the weights of ``model`` mix dtypes."""
    weight_dtypes = floating_point_weight_dtypes(model)
    if len(weight_dtypes) > 1:
        raise MixedWeightDtypeError(
            f"model {model_name} loaded with weights in several dtypes "
            f"({', '.join(sorted(weight_dtypes))}); another model load changed the "
            "torch default dtype during the load"
        )


def load_model_exclusively[LoadedModel](
    load_model: Callable[[], LoadedModel],
    model_name: str,
    torch_module_of: Callable[[LoadedModel], Any] | None = None,
) -> LoadedModel:
    """Run ``load_model`` with no other guarded model load running, and verify the weights.

    ``torch_module_of`` returns the ``torch.nn.Module`` inside the loaded object
    (a ``HuggingFaceEmbeddings`` wrapper, a ``transformers`` pipeline); without
    ``torch_module_of`` the loaded object is verified directly. A model with
    mixed weight dtypes is loaded once more, then refused.
    """
    with MODEL_LOAD_LOCK:
        for attempt in range(1, MODEL_LOAD_ATTEMPTS + 1):
            loaded_model = load_model()
            torch_module = (
                torch_module_of(loaded_model) if torch_module_of else loaded_model
            )
            try:
                require_uniform_weight_dtype(torch_module, model_name)
            except MixedWeightDtypeError as mixed_weight_dtype_error:
                if attempt == MODEL_LOAD_ATTEMPTS:
                    raise
                logger.error("%s; loading the model again", mixed_weight_dtype_error)
                continue
            return loaded_model
    raise AssertionError("unreachable: the load loop returns or raises")


def load_store_embeddings(embedding_model: str) -> Any:
    """Load the LangChain embeddings object of a store vector index, guarded.

    ``embedding_model`` is the Hugging Face model name without the
    ``huggingface:`` prefix. The returned object is passed to ``IndexConfig``
    as ``embed`` in place of the ``huggingface:<model>`` string, because the
    string form loads the model inside the store with no guard.
    """

    def _load_embeddings() -> Any:
        from langchain.embeddings import init_embeddings

        return init_embeddings("huggingface:" + embedding_model)

    return load_model_exclusively(
        _load_embeddings,
        embedding_model,
        torch_module_of=lambda embeddings: getattr(embeddings, "_client", None),
    )
