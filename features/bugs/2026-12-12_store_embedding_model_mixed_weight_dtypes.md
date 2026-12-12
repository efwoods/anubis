# Store searches failed in production: embedding model loaded with mixed weight dtypes

**Date:** 2026-12-12 (production API started 21:27 UTC)

## Symptom

- `calibrate_ground_truth` at the end of the NAVI upload batch: `asearch over quotes failed (expected m1 and m2 to have the same dtype, but got: c10::BFloat16 != float)`.
- `POST /message/{assistant_id}` for NAVI at 21:32:49 UTC answered 422; `load_consciousness` logged the same error while reading the psychological profile and the current emotional state.

## Cause

`transformers` builds a model inside `local_torch_dtype`, which calls `torch.set_default_dtype`. The torch default dtype is one setting for the whole process. At startup the lifespan started the Go Emotions warm-up on a worker thread (float32) and, on the main thread, built `app.state.store`, whose `huggingface:microsoft/harrier-oss-v1-270m` embedding model has bfloat16 weights. The Go Emotions load changed the default dtype while the embedding model was half built, so the embedding model carried bfloat16 layers and float32 layers. The embedding model loaded without error and then failed on every forward pass until the next restart.

Reproduced in the production image: changing the default dtype to float32 after the 60th `torch.nn.Linear` of the embedding model gives 109 bfloat16 and 130 float32 tensors and the identical error in `modeling_gemma3.py` (`self.o_proj`).

## Fix

- `src/anubis/utils/model_load_guard.py`: `load_model_exclusively` runs every model load under one lock and refuses (after one more load) a model whose weights mix floating-point dtypes; `load_store_embeddings` builds the embeddings object of `app.state.store` under the guard.
- The Go Emotions pipeline, the shared sentence embedder and `make_text_encoder` load through the guard.
- The reference-audio similarity check uses the shared sentence embedder; the reference-audio similarity check loaded a new model on every promoted upload before.

## Still open

- The LangGraph platform store loads the embedding model named in `langgraph.json` outside the guard, before the lifespan starts any thread.
