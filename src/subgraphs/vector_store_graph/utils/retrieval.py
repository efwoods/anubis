"""Manage the configuration of various retrievers.

This module provides functionality to create and manage retrievers for different
vector store backends, specifically Elasticsearch, Pinecone, and MongoDB.

The retrievers support filtering results by user_id to ensure data isolation between users.
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncGenerator, Generator

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever

logger = logging.getLogger(__name__)


## Encoder constructors
async def make_text_encoder(model: str = "microsoft/harrier-oss-v1-270m") -> Embeddings:
    """Connect to the configured text encoder."""
    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info(f"Make text encoder  ENTRYPOINT")
    from src.anubis.utils.model_load_guard import load_model_exclusively

    def _load_text_encoder() -> Embeddings:
        return load_model_exclusively(
            lambda: HuggingFaceEmbeddings(
                model_name=model,
                model_kwargs={"local_files_only": False, "trust_remote_code": False},
                # Optional: specify exact cache path
                cache_folder="src/models/",
            ),
            model,
            torch_module_of=lambda embeddings: getattr(embeddings, "_client", None),
        )

    embeddings = await asyncio.to_thread(_load_text_encoder)

    return embeddings
