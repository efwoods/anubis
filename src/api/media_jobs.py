"""In-process registry for background media-processing jobs.

``/update_avatar_identity_with_media`` used to block on the full ``process_media``
graph and timed out (~2 min) on long jobs — diarized audio, PDFs, and especially
YouTube playlists that expand into many videos. Instead, the endpoint now starts a
job (this module) and returns immediately; a separate SSE endpoint streams progress.

The job runs the already-compiled graph **in-process** (so the file bytes already
read from the upload and the live ``store`` need no JSON serialization). Graph nodes
emit ``{"type": "media_progress", ...}`` custom events via ``get_stream_writer()``
(the same mechanism the chat graph uses for ``assistant_token``);
``run_single_item_job`` forwards them into the job's event buffer (and the batch
master's aggregate buffer).

NOTE: the registry is per-process. The LangGraph deployment here runs the graph
in-process, so a progress request lands on the same process that owns the job. A
future multi-worker deployment would need a shared store (Redis) or the LangGraph
runs API instead.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

# Keep finished jobs around briefly so a late/reconnecting progress client can still
# read the final result, then drop them so the registry doesn't grow unbounded.
_FINISHED_TTL_SECONDS = 30 * 60
_MAX_JOBS = 1000


@dataclass
class MediaJob:
    """A single background media-processing job and its progress buffer.

    A batch upload produces one **master** job (``is_master=True``, ``child_ids``
    populated) plus one **child** job per top-level item (``parent_id`` set,
    ``filename`` / ``namespace_filename`` identifying the item). The master
    aggregates every child's progress events; each child also has its own buffer so
    a client can stream a single item. Either can be cancelled via its ``task``.
    """

    job_id: str
    user_id: str
    assistant_id: Optional[str]
    status: str = "queued"  # queued | running | completed | error | cancelled
    created_at: float = field(default_factory=time.time)
    # Epoch seconds when file processing actually began (status -> running) and
    # when it finished (completion or error), set by run_single_item_job /
    # run_batch_media_job / finish_job.
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    # Wall-clock seconds from processing start to completion/error, set by finish_job.
    duration_seconds: Optional[float] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    # Master/child wiring. ``parent_id`` is set on children; ``child_ids`` and
    # ``is_master`` on the batch master. ``filename`` / ``namespace_filename``
    # identify a child's single item (used for rollback + per-item reporting).
    is_master: bool = False
    parent_id: Optional[str] = None
    child_ids: List[str] = field(default_factory=list)
    filename: Optional[str] = None
    namespace_filename: Optional[str] = None
    # Set when a cancel was requested so progress subscribers and the runner can
    # see the item/batch is being torn down.
    cancelled: bool = False
    # Pre-request token estimate for this child's item (image dimensions,
    # audio/video duration, extracted-text words — see billing/estimation.py),
    # stamped at submit (or at playlist expansion) so job status/progress can
    # show what the item was billed against.
    estimated_tokens: int | None = None
    # Probed length of this child's audio/video in seconds (None for items that
    # are not speech media) and the wall-clock processing time expected for it:
    # ``estimated_media_seconds`` x ``media_preprocessing_seconds_per_media_second``
    # (GlobalContext). Stamped at submit (or at playlist expansion); shown on the
    # upload card as "about N min" and carried on every progress frame so the
    # client can show time remaining. A master job reports the sum of its
    # children (see ``job_estimated_processing_seconds``).
    estimated_media_seconds: float | None = None
    estimated_processing_seconds: float | None = None
    # How many Documents this job indexed into the ``quote`` namespace — the
    # avatar's direct quotes. ``run_batch_media_job`` recalibrates the avatar's
    # direct-quote cloud after the batch only when this is non-zero, so a
    # PDF-only or identity-only upload does not pay for a leave-one-out fit that
    # would produce exactly the previous result. Counted from the store writes
    # the graph reports (``indexed_namespace_counts``), and accumulated onto both
    # the child and its master.
    #
    # Lives on the job rather than in ``result`` because a child that ends in
    # ``error`` is finished with no result dict at all, which would discard the
    # count for a partially successful item.
    indexed_quote_document_count: int = 0
    # Identity documents this job indexed. Fact verification runs after the
    # batch only when the batch actually taught the avatar something.
    indexed_identity_document_count: int = 0
    # Seconds of the avatar's speech this job added to the voice corpus, summed
    # from the ``voice_clip_collected`` progress events onto the child and the
    # master. A Voice-section batch reads the master's total to decide whether
    # the instant clone is rebuilt, and to tell the owner what changed.
    voice_seconds_collected: float = 0.0
    # AI monitoring: the terms-of-service verdict that stopped this item (or, on
    # the master, the first child's verdict). Set from the graph's
    # ``moderation_violation`` progress event; the batch runner then bans the
    # uploader through the callback the upload endpoint supplies.
    moderation_violation: Optional[Dict[str, Any]] = None
    # Append-only history of progress payloads. Subscribers replay from index 0,
    # then wait on ``_updated`` for new appends — this supports late joiners and
    # multiple concurrent subscribers.
    events: List[Dict[str, Any]] = field(default_factory=list)
    _updated: asyncio.Event = field(default_factory=asyncio.Event)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    task: Optional[asyncio.Task] = None


# Shared per-batch concurrency limiters, keyed by master job_id. The graph node
# looks the semaphore up (lazy import) so every item in a batch — and every
# playlist/linktree child that expands inside it — draws from one global pool of
# ``media_processing_concurrency`` slots instead of N independent per-item pools.
_batch_semaphores: Dict[str, asyncio.Semaphore] = {}


def set_batch_semaphore(master_job_id: str, semaphore: asyncio.Semaphore) -> None:
    """Register the shared concurrency limiter for a batch."""
    _batch_semaphores[master_job_id] = semaphore


def get_batch_semaphore(master_job_id: Optional[str]) -> Optional[asyncio.Semaphore]:
    """Return the shared limiter for a batch, or ``None`` if unknown."""
    if not master_job_id:
        return None
    return _batch_semaphores.get(master_job_id)


def clear_batch_semaphore(master_job_id: str) -> None:
    """Drop a batch's limiter once the batch is done."""
    _batch_semaphores.pop(master_job_id, None)


def create_master_job(
    registry: Dict[str, MediaJob], user_id: str, assistant_id: Optional[str]
) -> MediaJob:
    """Register and return the batch master job (no items attached yet)."""
    _cleanup(registry)
    job = MediaJob(
        job_id=str(uuid4()),
        user_id=user_id,
        assistant_id=assistant_id,
        is_master=True,
    )
    registry[job.job_id] = job
    return job


def create_child_job(
    registry: Dict[str, MediaJob],
    *,
    user_id: str,
    assistant_id: Optional[str],
    parent_id: str,
    filename: Optional[str],
    namespace_filename: Optional[str],
    estimated_tokens: int | None = None,
    estimated_media_seconds: float | None = None,
    estimated_processing_seconds: float | None = None,
) -> MediaJob:
    """Register and return one per-item child job under ``parent_id``."""
    job = MediaJob(
        job_id=str(uuid4()),
        user_id=user_id,
        assistant_id=assistant_id,
        parent_id=parent_id,
        filename=filename,
        namespace_filename=namespace_filename,
        estimated_tokens=estimated_tokens,
        estimated_media_seconds=estimated_media_seconds,
        estimated_processing_seconds=estimated_processing_seconds,
    )
    registry[job.job_id] = job
    return job


def get_job(registry: Dict[str, MediaJob], job_id: str) -> Optional[MediaJob]:
    """Return the job for ``job_id``, or ``None`` if unknown/expired."""
    return registry.get(job_id)


def estimate_processing_seconds(
    estimated_media_seconds: float | None,
    seconds_per_media_second: float | None,
) -> float | None:
    """Return the expected wall-clock processing time for a speech item.

    ``estimated_media_seconds`` is the probed audio/video length;
    ``seconds_per_media_second`` is ``media_preprocessing_seconds_per_media_second``
    from ``GlobalContext`` (default one second of processing per second of media).
    Returns ``None`` when the item is not timed media or the factor is unset, so a
    document or image never shows a bogus countdown.
    """
    if estimated_media_seconds is None or seconds_per_media_second is None:
        return None
    try:
        media_seconds = float(estimated_media_seconds)
        factor = float(seconds_per_media_second)
    except (TypeError, ValueError):
        return None
    if media_seconds <= 0 or factor <= 0:
        return None
    return round(media_seconds * factor, 1)


def job_estimated_processing_seconds(
    registry: Dict[str, MediaJob], job: MediaJob
) -> float | None:
    """Return the processing-time estimate to show for ``job``.

    A child reports its own estimate. A master reports the sum over its children
    that carry one (an upper bound: children run concurrently up to the batch's
    concurrency limit), or ``None`` when no child is timed media.
    """
    if not job.is_master:
        return job.estimated_processing_seconds
    child_estimates = [
        registry[child_id].estimated_processing_seconds
        for child_id in job.child_ids
        if child_id in registry
        and registry[child_id].estimated_processing_seconds is not None
    ]
    if not child_estimates:
        return None
    return round(sum(child_estimates), 1)


def job_estimated_media_seconds(
    registry: Dict[str, MediaJob], job: MediaJob
) -> float | None:
    """Return the probed audio/video seconds for ``job`` (a master sums its children)."""
    if not job.is_master:
        return job.estimated_media_seconds
    child_durations = [
        registry[child_id].estimated_media_seconds
        for child_id in job.child_ids
        if child_id in registry
        and registry[child_id].estimated_media_seconds is not None
    ]
    if not child_durations:
        return None
    return round(sum(child_durations), 1)


def add_event(job: MediaJob, payload: Dict[str, Any]) -> None:
    """Append a progress payload and wake any waiting subscribers."""
    job.events.append(payload)
    job._updated.set()


MODEL_PROVIDER_CREDIT_EXHAUSTED_MESSAGE = (
    "Nothing was added: the service's credit with the model provider is used up, "
    "so the upload could not be read. Add credit to the model provider account, "
    "then upload again."
)


def finish_job(
    job: MediaJob,
    *,
    result: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
    cancelled: bool = False,
) -> None:
    """Mark the job completed, errored, or cancelled and wake subscribers.

    Idempotent: a job already ``done`` (e.g. a child that finished a moment before
    a batch cancel reached it) is left untouched.
    """
    if job.done.is_set():
        return
    job.finished_at = time.time()
    # Measure from when processing actually started; fall back to creation time
    # if the job errored before it began running.
    job.duration_seconds = round(
        job.finished_at - (job.started_at or job.created_at), 3
    )
    if cancelled:
        job.status = "cancelled"
        job.cancelled = True
        if result is not None:
            job.result = result
    elif error is not None:
        job.status = "error"
        job.error = error
        if result is not None:
            job.result = result
    else:
        job.status = "completed"
        job.result = result
    job._updated.set()
    job.done.set()


def _cleanup(registry: Dict[str, MediaJob]) -> None:
    """Drop finished jobs past their TTL; trim oldest if the registry is too large."""
    now = time.time()
    stale = [
        jid
        for jid, job in registry.items()
        if job.finished_at is not None
        and now - job.finished_at > _FINISHED_TTL_SECONDS
    ]
    for jid in stale:
        registry.pop(jid, None)

    if len(registry) > _MAX_JOBS:
        oldest = sorted(registry.values(), key=lambda j: j.created_at)
        for job in oldest[: len(registry) - _MAX_JOBS]:
            registry.pop(job.job_id, None)


def _record_voice_seconds(
    child: MediaJob, master: MediaJob, payload: Dict[str, Any]
) -> None:
    """Add a ``voice_clip_collected`` event's seconds to the child and the master."""
    try:
        clip_seconds = float(payload.get("seconds") or 0.0)
    except (TypeError, ValueError):
        return
    if clip_seconds > 0:
        child.voice_seconds_collected += clip_seconds
        master.voice_seconds_collected += clip_seconds


async def run_voice_upload_item_job(
    child: MediaJob,
    master: MediaJob,
    media_file: Dict[str, Any],
    config: Dict[str, Any],
    store: Any,
    context: Any,
) -> None:
    """Add an already-indexed Voice-section item's speech to the voice corpus.

    Runs instead of the ``process_media`` graph, which would skip the item as
    already indexed. The avatar's turns are read from the diarization stored
    when the item was first processed, so no diarizer call is made and nothing
    is written to the store. Never raises: the outcome lands on the child job.
    """
    from src.anubis.utils.voice.voice_upload import (
        VoiceUploadError,
        collect_voice_from_indexed_item,
    )

    assistant_context = config.get("configurable", {}).get("assistant_ctx", {}) or {}
    assistant_metadata = assistant_context.get("metadata") or {}

    def _emit(payload: Dict[str, Any]) -> None:
        progress_payload = {"type": "media_progress", **payload}
        add_event(child, progress_payload)
        add_event(
            master,
            {
                **progress_payload,
                "item_job_id": child.job_id,
                "item_filename": child.filename,
            },
        )
        if payload.get("stage") == "voice_clip_collected":
            _record_voice_seconds(child, master, payload)

    try:
        child.started_at = time.time()
        child.status = "running"
        clip_seconds = await collect_voice_from_indexed_item(
            store,
            context,
            user_id=child.user_id,
            assistant_id=str(child.assistant_id or ""),
            media_file=media_file,
            avatar_name=str(assistant_context.get("name") or ""),
            is_personal_avatar=assistant_metadata.get("is_personal_avatar_of_creator")
            is True,
            emit=_emit,
        )
        finish_job(
            child,
            result={
                "items_processed": 1,
                "indexed": 0,
                "skipped": 1,
                "filename": child.filename,
                "namespace_filename": child.namespace_filename,
                "voice_seconds_collected": clip_seconds,
                "message": (
                    f"Added {clip_seconds:.0f}s of speech to the voice from the "
                    "earlier processing of this item"
                ),
            },
        )
    except asyncio.CancelledError:
        finish_job(
            child,
            cancelled=True,
            result={"message": "Item processing cancelled", "filename": child.filename},
        )
        raise
    except VoiceUploadError as voice_upload_error:
        finish_job(child, error=str(voice_upload_error))
    except Exception as exc:  # noqa: BLE001 - surface every failure via the child job
        logger.exception("Voice upload job %s failed: %s", child.job_id, exc)
        finish_job(child, error=str(exc))


async def run_single_item_job(
    child: MediaJob,
    master: MediaJob,
    media_file: Dict[str, Any],
    config: Dict[str, Any],
    store: Any,
    context: Any,
    existing_namespaces: Optional[List[str]] = None,
) -> None:
    """Run the ``process_media`` graph for a single top-level item.

    Progress events are forwarded to **both** the child's own buffer and the
    master's aggregate buffer (tagged with the child's ``job_id``/``filename`` so
    the master stream can attribute each event). ``item_job_id`` / ``master_job_id``
    are threaded through ``config.configurable`` so the graph stamps them onto every
    indexed Document — that is what lets a per-item or batch cancel delete exactly
    the rows this run wrote (including playlist children). Never raises: a failure
    or cancellation lands on the child job.
    """
    item_config = {
        **config,
        "configurable": {
            **config.get("configurable", {}),
            "item_job_id": child.job_id,
            "master_job_id": master.job_id,
            # Every model call the graph makes for this item is recorded in
            # ``api_metrics`` stamped with this id (the recorder attached in
            # ``init_model`` reads it off the run's metadata), which is what makes
            # the upload's recorded cost match the vendor invoice and lets the
            # upload's real token consumption — not the pre-upload estimate —
            # reach the Stripe meter the billing portal reads.
            "media_job_id": child.job_id,
        },
    }
    try:
        from src.subgraphs.process_media_graph.process_media_graph_api_endpoint import (
            workflow,
        )

        compiled = workflow.compile(store=store)
        child.started_at = time.time()
        child.status = "running"

        # The graph swallows per-item failures (partial success) and reports them
        # as ``item_error`` events + an ``errors``/``indexed`` count on
        # ``converting_complete`` rather than raising. Track those so this item's
        # job status reflects whether it actually produced anything — otherwise a
        # video that failed (e.g. missing reference audio) would still report
        # "completed". See convert_media_list_to_text_document.
        item_errors: List[str] = []
        # Items verified against the avatar and not indexed: ``rejected`` when
        # the text is not a source for the avatar (navigation, a namesake),
        # ``needs_review`` when the verification could not decide.
        items_not_indexed: Dict[str, List[Dict[str, Any]]] = {
            "rejected": [],
            "needs_review": [],
        }
        last_complete: Optional[Dict[str, Any]] = None

        # index_docs does not raise on per-file indexing failures; it reports
        # them on ``failed_to_index_files`` (accumulated via operator.add). We
        # collect those entries from the "updates" stream so the silent-success
        # bug stays fixed — the failed files are surfaced on the job result
        # rather than the upload reporting success unconditionally.
        failed_files: List[Dict[str, Any]] = []
        stored_document_count = 0
        async for item in compiled.astream(
            {
                "media_files": [media_file],
                "existing_namespaces": list(existing_namespaces or []),
            },
            config=item_config,
            context=context,
            stream_mode=["custom", "updates"],
            subgraphs=True,
        ):
            if not isinstance(item, tuple) or len(item) != 3:
                continue
            _ns, mode, payload = item
            if mode == "updates" and isinstance(payload, dict):
                for node_update in payload.values():
                    if isinstance(node_update, dict):
                        failed_files.extend(
                            node_update.get("failed_to_index_files") or []
                        )
            if (
                mode == "custom"
                and isinstance(payload, dict)
                and payload.get("type") == "media_progress"
            ):
                add_event(child, payload)
                # Mirror into the master stream, attributed to this item.
                add_event(
                    master,
                    {
                        **payload,
                        "item_job_id": child.job_id,
                        "item_filename": child.filename,
                    },
                )
                stage = payload.get("stage")
                if stage == "item_error":
                    item_errors.append(str(payload.get("error") or "unknown"))
                elif stage in ("item_rejected", "item_needs_review"):
                    items_not_indexed[
                        "rejected" if stage == "item_rejected" else "needs_review"
                    ].append(
                        {
                            "filename": payload.get("filename") or child.filename,
                            "source_relation_to_avatar": payload.get(
                                "source_relation_to_avatar"
                            ),
                            "reason": payload.get("reason"),
                        }
                    )
                elif stage == "moderation_violation":
                    child.moderation_violation = {
                        "violation": True,
                        "reasoning": payload.get("reasoning"),
                        "violated_clauses": payload.get("violated_clauses"),
                        "source": payload.get("source") or child.filename,
                    }
                    if master.moderation_violation is None:
                        master.moderation_violation = dict(child.moderation_violation)
                elif stage == "converting_complete":
                    last_complete = payload
                elif stage == "voice_clip_collected":
                    _record_voice_seconds(child, master, payload)
                elif stage == "indexed_namespace_counts":
                    # Accumulated onto the master as well as the child: the
                    # once-per-upload recalibration decision is made at the batch
                    # level, and one video out of eighteen contributing quotes is
                    # enough to make the whole batch worth recalibrating. The
                    # payload crosses the graph boundary, so validate its shape
                    # rather than trusting it.
                    namespace_counts = payload.get("namespace_counts")
                    if isinstance(namespace_counts, dict):
                        stored_document_count += sum(
                            count
                            for count in namespace_counts.values()
                            if isinstance(count, int)
                        )
                        quote_document_count = namespace_counts.get("quote", 0)
                        if isinstance(quote_document_count, int) and quote_document_count > 0:
                            child.indexed_quote_document_count += quote_document_count
                            master.indexed_quote_document_count += quote_document_count
                        identity_document_count = namespace_counts.get("identity", 0)
                        if (
                            isinstance(identity_document_count, int)
                            and identity_document_count > 0
                        ):
                            child.indexed_identity_document_count += identity_document_count
                            master.indexed_identity_document_count += identity_document_count

        # Decide the item's final status from what the graph actually did. A total
        # failure (errors and nothing indexed — e.g. a video with no subtitles and
        # no reference audio) is an error; a partial failure (some children of a
        # playlist failed but others indexed) stays completed with the errors
        # surfaced in the result.
        indexed = (last_complete or {}).get("indexed")
        skipped = (last_complete or {}).get("skipped")
        if child.moderation_violation is not None:
            # The graph refused this item before anything was indexed, so it is
            # finished as an error carrying the reason rather than as a partial
            # success: nothing about this upload reached the avatar.
            finish_job(
                child,
                error=(
                    "Content violates the terms of service; nothing was indexed. "
                    + str(child.moderation_violation.get("reasoning") or "")
                ).strip(),
            )
        elif item_errors and not indexed:
            finish_job(child, error=_describe_item_errors(item_errors))
        elif failed_files and not stored_document_count:
            # The graph converted the item, and the store refused the documents.
            finish_job(
                child,
                error="The documents could not be stored: "
                + _describe_item_errors(
                    [
                        str(failed_file.get("error") or "indexing error")
                        for failed_file in failed_files
                    ]
                ),
            )
        else:
            finish_job(
                child,
                result={
                    "items_processed": 1,
                    "indexed": indexed,
                    "skipped": skipped,
                    "errors": item_errors or None,
                    "failed_files": failed_files or None,
                    "rejected": items_not_indexed["rejected"] or None,
                    "needs_review": items_not_indexed["needs_review"] or None,
                    "filename": child.filename,
                    "namespace_filename": child.namespace_filename,
                    "message": (
                        "Item already indexed; skipped"
                        if (indexed == 0 and skipped)
                        else (
                            "Not a source for the avatar; nothing was indexed"
                            if (not indexed and items_not_indexed["rejected"])
                            else (
                                "The relation of the item to the avatar could not "
                                "be verified; nothing was indexed"
                                if (not indexed and items_not_indexed["needs_review"])
                                else "Media processed and indexed successfully"
                            )
                        )
                    ),
                },
            )
    except asyncio.CancelledError:
        # A per-item or batch cancel tore this task down. Record it and re-raise so
        # the orchestrator's gather sees the cancellation.
        finish_job(
            child,
            cancelled=True,
            result={"message": "Item processing cancelled", "filename": child.filename},
        )
        raise
    except Exception as exc:  # noqa: BLE001 - surface every failure via the child job
        logger.exception("Media item job %s failed: %s", child.job_id, exc)
        finish_job(child, error=str(exc))


def _describe_item_errors(item_errors: List[str]) -> str:
    """Join the distinct errors of one item, naming an empty vendor credit balance plainly."""
    from src.anubis.utils.model import vendor_credit_is_exhausted

    if any(
        vendor_credit_is_exhausted(RuntimeError(item_error))
        for item_error in item_errors
    ):
        return MODEL_PROVIDER_CREDIT_EXHAUSTED_MESSAGE
    return "; ".join(list(dict.fromkeys(item_errors))[:10])


async def _verify_facts_after_batch(
    master: MediaJob, store: Any, context: Any, config: Dict[str, Any]
) -> None:
    """Fact-check what this batch taught the avatar, once the whole batch has indexed.

    Media used to be indexed and believed. Nothing compared a new claim against
    what the avatar already held, so an upload could quietly contradict a stored
    fact and the avatar would hold both. This runs the verification stages deep
    research already uses — extract the claims, cluster the ones making the same
    claim alongside the facts the avatar holds, judge each cluster, apply what
    agrees and hold back what contradicts — over the documents this batch
    indexed.

    Contradictions are written to the same store the researched ones use, so the
    owner settles them through the one review, in the conversation and in avatar
    settings.

    Never raises. The documents are already indexed; an upload that could not be
    fact-checked must not be reported as a failed upload.
    """
    if master.cancelled or store is None or not master.assistant_id:
        return
    if master.indexed_identity_document_count <= 0:
        return
    try:
        from src.anubis.utils.research.deep_research import identity_namespace
        from src.anubis.utils.research.media_fact_verification import (
            verify_facts_from_media,
        )

        limit = int(getattr(context, "media_fact_verification_max_documents", 0) or 0)
        if limit <= 0:
            return

        # The documents this batch indexed are the newest in the namespace, so
        # the newest N are read back rather than threaded through every graph.
        items = await store.asearch(
            identity_namespace(master.user_id, master.assistant_id), limit=1000
        )
        documents = _newest_indexed_documents(items, limit=limit)
        if not documents:
            return

        add_event(
            master,
            {
                "type": "media_progress",
                "stage": "verifying_facts",
                "documents": len(documents),
            },
        )
        assistant_ctx = (config.get("configurable") or {}).get("assistant_ctx") or {}
        summary = await verify_facts_from_media(
            store,
            context,
            creator_id=master.user_id,
            assistant_id=master.assistant_id,
            subject_name=str(assistant_ctx.get("name") or master.assistant_id),
            documents=documents,
            emit=lambda payload: add_event(master, {**payload, "type": "media_progress"}),
            is_cancelled=lambda: master.cancelled,
        )
        add_event(
            master,
            {"type": "media_progress", "stage": "facts_verified", **summary},
        )
    except Exception as verification_error:  # noqa: BLE001 - the upload still succeeded
        logger.warning(
            "Batch %s could not verify the facts it indexed: %s",
            master.job_id,
            verification_error,
            exc_info=True,
        )


def _newest_indexed_documents(items: Any, *, limit: int) -> List[Dict[str, Any]]:
    """The most recently indexed identity documents, newest first.

    A store item wraps the document as serialized JSON; only the page content and
    metadata are needed here, so the rest is left alone.
    """
    documents: List[Dict[str, Any]] = []
    for item in items or []:
        value = getattr(item, "value", None) or {}
        document = value.get("document") if isinstance(value, dict) else None
        kwargs = (document or {}).get("kwargs") if isinstance(document, dict) else None
        if not isinstance(kwargs, dict):
            continue
        documents.append(
            {
                "page_content": kwargs.get("page_content") or "",
                "metadata": kwargs.get("metadata") or {},
            }
        )
    documents.sort(
        key=lambda entry: str((entry.get("metadata") or {}).get("created_at") or ""),
        reverse=True,
    )
    return documents[:limit]


async def _calibrate_ground_truth_after_batch(
    master: MediaJob, store: Any, context: Any, *, force: bool = False
) -> None:
    """Refit the avatar's direct-quote cloud once, after a whole batch indexes.

    The avatar's replies are scored against a cloud fitted from the target's own
    direct quotes (empirical Mahalanobis threshold + IsolationForest, read back by
    the message path). That fit is derived state: it only exists if something
    recalculates it after new quotes land, and until it does the message path
    silently reports no direct-quote comparison at all.

    Why the fit happens HERE, once per batch, rather than per media item or inside
    the graph: ``calibrate_ground_truth`` reads the avatar's ENTIRE quote corpus
    from the store on every call and refits from scratch, at a cost quadratic in
    corpus size (leave-one-out covariance estimation). Running it per item would
    make an eighteen-video upload do the same whole-corpus fit eighteen times over
    and throw away the first seventeen results. This point is downstream of every
    ingestion path and of all indexing, and is reached exactly once per upload —
    playlist children are expanded into the same batch before the gather, so they
    are included too.

    Never raises. Recalibration failing must not turn a successful upload into a
    failed one: the documents are already indexed, and the degraded state (no
    refreshed threshold or model) is the same state the message path already
    handles by omitting the direct-quote comparison until the next upload or an
    explicit recalibration.
    """
    if master.cancelled:
        # A cancelled batch has its indexed rows rolled back, so fitting over them
        # would bake documents into the cloud that are about to disappear.
        return
    if not master.assistant_id or store is None:
        return
    # ``force`` is set when a caller asked for a recalibration outright rather than
    # as a side effect of an upload — the point of that request is to fit a corpus
    # that is ALREADY in the store, so the "did this batch add quotes" gate would
    # reject exactly the case the caller wants.
    if not force and master.indexed_quote_document_count <= 0:
        logger.info(
            "Batch %s indexed no direct quotes; skipping ground-truth calibration",
            master.job_id,
        )
        return

    # Surfaced on the master's progress stream so a client watching a large upload
    # can tell the batch is still doing real work rather than having hung between
    # the last item finishing and the terminal event.
    add_event(
        master,
        {
            "type": "media_progress",
            "stage": "calibrating",
            "quote_documents_indexed": master.indexed_quote_document_count,
        },
    )

    # Imported lazily, matching every other call site: the module pulls in numpy,
    # scikit-learn and the phrase miner, none of which belong in API import cost.
    from src.subgraphs.process_media_graph.utils.calibrate_ground_truth import (
        calibrate_ground_truth_from_stored_corpus,
    )

    calibration_timeout_seconds = getattr(
        context, "ground_truth_calibration_timeout_seconds", None
    ) or 1800.0

    try:
        await asyncio.wait_for(
            calibrate_ground_truth_from_stored_corpus(
                store=store,
                assistant_id=master.assistant_id,
                user_id=master.user_id,
            ),
            timeout=calibration_timeout_seconds,
        )
    except asyncio.TimeoutError:
        logger.warning(
            "Ground-truth calibration for %s exceeded %.0fs; the upload is complete "
            "and the direct-quote comparison stays on its previous fit",
            master.assistant_id,
            calibration_timeout_seconds,
        )
        add_event(
            master,
            {
                "type": "media_progress",
                "stage": "calibrating_skipped",
                "reason": f"timed out after {calibration_timeout_seconds:.0f}s",
            },
        )
        return
    except asyncio.CancelledError:
        # A batch cancel tore this down; let the orchestrator's handler see it.
        raise
    except Exception as calibration_error:  # noqa: BLE001 - best-effort derived state
        logger.warning(
            "calibrate_ground_truth failed for %s (%s); the upload is complete and "
            "the direct-quote comparison stays on its previous fit",
            master.assistant_id,
            calibration_error,
        )
        add_event(
            master,
            {
                "type": "media_progress",
                "stage": "calibrating_skipped",
                "reason": str(calibration_error),
            },
        )
        return

    add_event(
        master,
        {
            "type": "media_progress",
            "stage": "calibrating_complete",
            "quote_documents_indexed": master.indexed_quote_document_count,
        },
    )


async def run_batch_media_job(
    master: MediaJob,
    items: List[Dict[str, Any]],
    config: Dict[str, Any],
    store: Any,
    context: Any,
    concurrency: int,
    existing_namespaces: Optional[List[str]] = None,
    registry: Optional[Dict[str, MediaJob]] = None,
    deferred_expanders: Optional[
        List[Callable[[], Awaitable[Optional[List[Dict[str, Any]]]]]]
    ] = None,
    on_moderation_violation: Optional[
        Callable[[Dict[str, Any]], Awaitable[None]]
    ] = None,
    on_voice_upload_settled: Optional[
        Callable[[MediaJob], Awaitable[Optional[Dict[str, Any]]]]
    ] = None,
) -> None:
    """Orchestrate a batch: one child task per item, one shared concurrency pool.

    An item flagged ``voice_upload`` (added from the Voice section) whose key is
    already indexed runs ``run_voice_upload_item_job`` instead of the graph, so
    the avatar's speech is reused from the stored diarization.
    ``on_voice_upload_settled`` is awaited once every item has settled and
    before the master finishes; the upload endpoint passes the callback that
    rebuilds the instant clone, and the callback's return value is reported on
    the master's result as ``voice``.

    ``on_moderation_violation`` is awaited once, with the first child's verdict,
    when any item in the batch violated the terms of service; the upload endpoint
    passes the callback that bans the uploader. The graph has already routed the
    violating item to the end before anything was indexed, so this callback owns
    only the consequences the graph cannot reach: the ban row, the Stripe
    cancellation and refund, and the cache eviction.

    ``items`` is a list of ``{"child": MediaJob, "media_file": {...}}``. A single
    ``Semaphore(concurrency)`` is registered for this batch so every item — and
    every playlist/linktree child expanded inside the graph — draws from one global
    pool of slots. Child tasks run concurrently; the master finishes once all have
    settled (completed, errored, or cancelled). Never raises.

    ``deferred_expanders`` are async callables (e.g. a YouTube playlist enumeration)
    awaited **here**, off the request path, so the upload endpoint can return ``202``
    without blocking on ``yt_dlp``. Each one yields per-video ``media_file`` dicts
    that are turned into fresh child jobs registered under this master (``registry``
    required) — so every playlist video gets its own progress/cancel id, created
    asynchronously rather than at request time.
    """
    semaphore = asyncio.Semaphore(max(1, concurrency))
    set_batch_semaphore(master.job_id, semaphore)
    master.started_at = time.time()
    master.status = "running"
    try:
        items = list(items)
        # Expand deferred sources (playlists) in the background, minting one child
        # job per discovered video. Guarded by ``master.cancelled`` so a cancel
        # that arrives mid-enumeration stops us from spawning more work.
        if deferred_expanders and registry is not None:
            for expander in deferred_expanders:
                if master.cancelled:
                    break
                try:
                    expanded = await expander()
                except Exception as exc:  # noqa: BLE001 - surface via master stream
                    logger.exception("Deferred media expansion failed: %s", exc)
                    add_event(
                        master,
                        {
                            "type": "media_progress",
                            "stage": "item_error",
                            "error": f"expansion into items failed: {exc}",
                        },
                    )
                    continue
                for media_file in expanded or []:
                    child = create_child_job(
                        registry,
                        user_id=master.user_id,
                        assistant_id=master.assistant_id,
                        parent_id=master.job_id,
                        filename=media_file.get("filename"),
                        namespace_filename=media_file.get("namespace_filename"),
                        estimated_tokens=media_file.get("estimated_tokens"),
                        estimated_media_seconds=media_file.get(
                            "estimated_media_seconds"
                        ),
                        estimated_processing_seconds=media_file.get(
                            "estimated_processing_seconds"
                        ),
                    )
                    master.child_ids.append(child.job_id)
                    items.append({"child": child, "media_file": media_file})
                    add_event(
                        master,
                        {
                            "type": "media_progress",
                            "stage": "playlist_child_added",
                            "item_job_id": child.job_id,
                            "item_filename": child.filename,
                            "estimated_tokens": child.estimated_tokens,
                            "estimated_media_seconds": child.estimated_media_seconds,
                            "estimated_processing_seconds": child.estimated_processing_seconds,
                        },
                    )

        already_indexed_namespaces = set(existing_namespaces or [])
        child_tasks: List[asyncio.Task] = []
        for spec in items:
            child: MediaJob = spec["child"]
            media_file: Dict[str, Any] = spec["media_file"]
            # A cancel may have landed during expansion (children created after the
            # cancel request weren't in its target set); settle them without running.
            if master.cancelled:
                finish_job(
                    child,
                    cancelled=True,
                    result={
                        "message": "Batch cancelled before item start",
                        "filename": child.filename,
                    },
                )
                continue
            if media_file.get("voice_upload") and (
                media_file.get("namespace_filename") in already_indexed_namespaces
            ):
                item_coroutine = run_voice_upload_item_job(
                    child, master, media_file, config, store, context
                )
            else:
                item_coroutine = run_single_item_job(
                    child,
                    master,
                    media_file,
                    config,
                    store,
                    context,
                    existing_namespaces=existing_namespaces,
                )
            task = asyncio.create_task(item_coroutine)
            child.task = task
            child_tasks.append(task)

        # Wait for every child to settle. return_exceptions keeps one cancelled or
        # failed item from aborting the gather (each child already recorded its own
        # outcome via run_single_item_job).
        await asyncio.gather(*child_tasks, return_exceptions=True)

        # A Voice-section batch changes the audible voice before the batch is
        # reported finished, so the owner's next speak request already uses the
        # voice that includes the new speech.
        voice_outcome: Optional[Dict[str, Any]] = None
        if on_voice_upload_settled is not None and not master.cancelled:
            try:
                voice_outcome = await on_voice_upload_settled(master)
            except Exception as voice_error:  # noqa: BLE001 - the clips are stored
                logger.exception(
                    "Voice update after upload batch %s failed: %s",
                    master.job_id,
                    voice_error,
                )

        # AI monitoring: a violating upload bans the uploader. Awaited here, once
        # per batch, so the ban is recorded before the batch reports finished and
        # before the post-batch calibration spends anything on content that was
        # refused.
        if master.moderation_violation is not None and on_moderation_violation is not None:
            add_event(
                master,
                {
                    "type": "media_progress",
                    "stage": "account_banned",
                    "reasoning": master.moderation_violation.get("reasoning"),
                },
            )
            try:
                await on_moderation_violation(master.moderation_violation)
            except Exception as ban_error:  # noqa: BLE001 - the batch still settles
                logger.exception("Ban after an upload violation failed: %s", ban_error)

        # Refit the avatar's direct-quote cloud from everything this batch just
        # indexed. Awaited inside the master's own task, before the batch is
        # reported finished: an upload is not really done until the avatar can be
        # scored against its own quotes, and keeping the await here means a batch
        # cancel tears the fit down with the rest of the batch, the time it takes
        # lands in the master's duration, and subscribers see the stage. A
        # detached task would escape cancellation and could outlive the registry.
        await _calibrate_ground_truth_after_batch(master, store, context)

        # Then check what the batch just taught the avatar against what the
        # avatar already believed. Same place, same reasons: downstream of every
        # ingestion path, reached once per upload, and awaited inside the
        # master's own task so a cancel tears it down with the batch.
        await _verify_facts_after_batch(master, store, context, config)

        children = [spec["child"] for spec in items]
        statuses = [c.status for c in children]
        if master.cancelled:
            finish_job(
                master,
                cancelled=True,
                result={
                    "message": "Batch cancelled",
                    "items": _summarize_children(children),
                },
            )
        else:
            # A batch in which every item failed is a failed batch. Reporting
            # such a batch as completed made the web application show success
            # for an upload that added nothing.
            child_errors = [
                child.error or "unknown" for child in children if child.status == "error"
            ]
            # A moderation refusal keeps the result's own moderation_violation report.
            every_item_failed = (
                bool(children)
                and len(child_errors) == len(children)
                and master.moderation_violation is None
            )
            finish_job(
                master,
                error=(
                    _describe_item_errors(child_errors) if every_item_failed else None
                ),
                result={
                    "items_total": len(children),
                    "items_completed": statuses.count("completed"),
                    "items_error": statuses.count("error"),
                    "items_cancelled": statuses.count("cancelled"),
                    "items": _summarize_children(children),
                    "moderation_violation": master.moderation_violation,
                    "voice_seconds_collected": master.voice_seconds_collected,
                    "voice": voice_outcome,
                    "message": (
                        "Upload refused: content violates the terms of service"
                        if master.moderation_violation is not None
                        else "Batch processing finished"
                    ),
                },
            )
    except Exception as exc:  # noqa: BLE001 - surface every failure via the master job
        logger.exception("Batch media job %s failed: %s", master.job_id, exc)
        finish_job(master, error=str(exc))
    finally:
        clear_batch_semaphore(master.job_id)


def _summarize_children(children: List[MediaJob]) -> List[Dict[str, Any]]:
    """Per-item status summary embedded in the master's final result."""
    return [
        {
            "job_id": c.job_id,
            "filename": c.filename,
            "namespace_filename": c.namespace_filename,
            "status": c.status,
            "estimated_tokens": c.estimated_tokens,
            "estimated_media_seconds": c.estimated_media_seconds,
            "estimated_processing_seconds": c.estimated_processing_seconds,
            "voice_seconds_collected": c.voice_seconds_collected,
            "error": c.error,
        }
        for c in children
    ]


def cancel_targets(
    registry: Dict[str, MediaJob], job: MediaJob
) -> List[MediaJob]:
    """The child jobs a cancel of ``job`` affects (itself, if it's a child)."""
    if job.is_master:
        return [registry[cid] for cid in job.child_ids if cid in registry]
    return [job]


def request_cancel(
    registry: Dict[str, MediaJob], job: MediaJob
) -> List[MediaJob]:
    """Flag ``job`` cancelled and cancel the running task(s).

    Returns the affected child jobs so the caller can roll back exactly what each
    wrote (by ``job_id`` / ``namespace_filename``). Cancelling a master flags every
    child and the master itself; the orchestrator then settles the master as
    ``cancelled``. Cancelling a child leaves the rest of the batch running.
    """
    targets = cancel_targets(registry, job)
    if job.is_master:
        job.cancelled = True
    for child in targets:
        child.cancelled = True
        task = child.task
        if task is not None and not task.done():
            task.cancel()
    return targets
