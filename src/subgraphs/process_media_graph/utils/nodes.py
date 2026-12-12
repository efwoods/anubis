# Nodes for Identifying and Handling each media type

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import NAMESPACE_URL, uuid4, uuid5

from langchain_core.documents import Document

logger = logging.getLogger(__name__)
import base64
import json
import os

# At top of file
import tempfile
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langgraph.config import get_stream_writer

# from langgraph.config import get_store
from langgraph.store.base import BaseStore

from src.anubis.utils.context import GlobalContext
from src.anubis.utils.state import GlobalState
from src.anubis.utils.voice.reference_audio import (
    read_usable_reference_audio,
    reference_audio_lock,
    store_reference_audio,
)


def _emit_media_progress(stage: str, **fields: Any) -> None:
    """Emit a ``media_progress`` custom event for the background-job SSE stream.

    Safe no-op when not running under a streaming context (e.g. plain ``ainvoke``).
    """
    try:
        writer = get_stream_writer()
        writer({"type": "media_progress", "stage": stage, **fields})
    except Exception:  # pragma: no cover - progress must never break processing
        pass


def emotion_media_tier_allows_generation(
    subscription_tier: str | None, minimum_tier: str | None
) -> bool:
    """Whether the submitter's tier reaches the emotion-media minimum tier.

    The tier travels with the media run in the runnable config (written by
    ``_start_media_batch``). A run that carries no tier at all — the graph
    driven from LangGraph Studio, a test, a script — is allowed, because the
    gate belongs to the paid API surface and must not silently disable
    generation everywhere else.
    """
    from src.anubis.utils.billing.tiers import (
        minimum_tier_from_value,
        tier_from_value,
        tier_meets_minimum,
    )

    if not subscription_tier:
        return True
    return tier_meets_minimum(
        tier_from_value(subscription_tier), minimum_tier_from_value(minimum_tier)
    )


async def _generate_emotion_media_after_reference_image(
    context: Any,
    user_id: str,
    assistant_id: str,
    reference_image_data_uri: str,
    subject: str | None = None,
    assessment: dict[str, Any] | None = None,
    subscription_tier: str | None = None,
    minimum_tier: str | None = None,
    previous_reference_image_data_uri: str | None = None,
) -> None:
    """Park generated media from the previous face; restore the new face's media.

    Stills and idle loops wait for an explicit regenerate from settings
    ("Create generative reference videos"). A portrait upload stores the
    reference image only — generating the other six stills without that
    trigger spent at the vendor and left faces voice mode would not use.

    Generated media from the previous portrait belongs to a different face, so
    the previous portrait's media must stop showing against the new reference.
    The media is parked under the previous portrait's fingerprint, never
    deleted: generation was paid for, and choosing the previous portrait again
    restores the media. Media parked earlier under the new portrait's
    fingerprint (the owner switching back to an earlier portrait) is restored.
    """
    from src.anubis.utils.media_assets import get_media_asset_repository
    from src.anubis.utils.media_generation.portrait_candidates import (
        switch_portrait_media,
    )

    del (
        context,
        user_id,
        subject,
        assessment,
        subscription_tier,
        minimum_tier,
    )

    repository = get_media_asset_repository()
    if repository is None:
        logger.info(
            "Emotion media parking skipped for %s (no repository)",
            assistant_id,
        )
        return

    await switch_portrait_media(
        repository,
        assistant_id=assistant_id,
        previous_image_data_uri=previous_reference_image_data_uri,
        next_image_data_uri=reference_image_data_uri,
    )


def _assistant_is_personal_avatar(config: Any) -> bool:
    """Whether the media job's avatar is the owner's personal avatar."""
    metadata = (
        (config or {})
        .get("configurable", {})
        .get("assistant_ctx", {})
        .get("metadata", {})
    )
    return bool(metadata.get("is_personal_avatar_of_creator") is True)


def _assistant_name(config: Any) -> str:
    return str(
        (config or {}).get("configurable", {}).get("assistant_ctx", {}).get("name")
        or ""
    )


def _assistant_description(config: Any) -> str:
    return str(
        (config or {})
        .get("configurable", {})
        .get("assistant_ctx", {})
        .get("description")
        or ""
    )


async def _collect_voice_clip_from_isolated_audio(
    context: Any,
    config: Any,
    *,
    user_id: str,
    assistant_id: str,
    audio_uri: str,
    filename: str | None,
    source_document_name: str | None,
    diarization: dict | None = None,
    target_speaker_labels: list[str] | None = None,
) -> float:
    """Isolate the dominant speaker across a reference recording and store it as a clip.

    ``diarization`` is the diarizer response the upload already paid for; with
    ``diarization`` given, the isolation cuts the clip from that response and
    makes no diarizer call. ``target_speaker_labels`` names the labels the
    reference identity check assigned to the avatar.

    Returns the seconds stored, which is zero when the isolation found no single
    speaker or anything failed, so the caller can fall back to cutting the
    diarized target turns instead.
    """
    from src.anubis.utils.media_assets import get_media_asset_repository
    from src.anubis.utils.voice.corpus import (
        active_instant_voice_id,
        add_voice_clip,
        voice_configured,
    )

    repository = get_media_asset_repository()
    if repository is None or not voice_configured(context):
        return 0.0
    try:
        # A voice sample is usually one person talking. Without
        # ``allow_single_speaker`` the isolation passes such audio through
        # with ``duration`` ``None`` and the corpus gains nothing.
        isolated = await isolate_dominant_speaker_audio_b64(
            audio_uri,
            context=context,
            filename=filename,
            content_type="audio/mp3",
            reference_audio=False,
            allow_single_speaker=True,
            diarization=diarization,
            target_speaker_labels=target_speaker_labels,
        )
        # An isolation that made a diarizer call of the isolation's own is a
        # paid call and is recorded like every other speech call.
        await record_speech_api_usage(
            isolated.get("diarization_response"), config, user_id, assistant_id
        )
        isolated_seconds = float(isolated.get("duration") or 0.0)
        isolated_audio = isolated.get("audio_base64_preprocessed") or ""
        if isolated_seconds <= 0 or not isolated_audio:
            logger.info(
                "Voice isolation of %s found no single speaker for %s; "
                "falling back to the diarized target turns",
                filename,
                assistant_id,
            )
            return 0.0
        record = await add_voice_clip(
            repository,
            context,
            user_id=user_id,
            assistant_id=assistant_id,
            audio_data_uri=isolated_audio,
            duration_seconds=isolated_seconds,
            source="reference_upload",
            source_document_name=source_document_name,
            is_personal_avatar=_assistant_is_personal_avatar(config),
            avatar_name=_assistant_name(config),
        )
        _emit_media_progress(
            "voice_clip_collected",
            seconds=isolated_seconds,
            collected_seconds=float(record.get("collected_seconds") or 0.0),
        )
        if active_instant_voice_id(record, context):
            _emit_media_progress("instant_clone_created")
        return isolated_seconds
    except Exception as clip_error:  # noqa: BLE001 - never fail the upload
        logger.warning(
            "Voice clip collection skipped for %s: %s", assistant_id, clip_error
        )
        return 0.0


async def _diarize_promoted_reference_upload(
    audio_uri: str,
    audio_name: Optional[str],
    context: Any,
    config: Any,
    user_id: str,
    assistant_id: str,
) -> Dict[str, Any]:
    """Make and record the single diarizer call of a promoted reference upload.

    No reference clip exists yet, so the call is made without one, and every
    speaker label of a chunked recording is prefixed with the chunk index so
    two different people never share one label.
    """
    diarization = await transcribe_audio_diarize(
        media_base64=audio_uri,
        context=context,
        encoded_reference_audio=None,
        filename=audio_name,
        content_type="audio/mp3",
        namespace_chunk_labels_without_reference=True,
    )
    await record_speech_api_usage(diarization, config, user_id, assistant_id)
    return diarization


def _relabel_reference_speaker_segments(
    diarization: Dict[str, Any],
    *,
    reference_written: bool,
    avatar_speaker_labels: Optional[List[str]],
    known_speaker_label: str,
) -> Dict[str, Any]:
    """Return the promoted upload's diarization with the avatar's turns labelled.

    A promoted reference upload is diarized once, without a reference clip, so
    no segment carries the known-speaker label. When the reference clip was
    written from this upload, the speaker the clip was cut from IS the avatar:
    the labels the reference identity check named, or else the speaker with
    the most talk time (the same selection ``isolate_dominant_speaker_audio_b64``
    made). Those segments are relabelled to ``known_speaker_label`` so the
    dialogue routing below reads the response exactly as the routing reads a
    diarizer call that was given the reference clip.

    When no reference clip was written, the response is returned unchanged:
    nobody in the recording was established as the avatar.
    """
    if not reference_written:
        return diarization
    segments = [
        dict(segment)
        for segment in (diarization.get("segments") or [])
        if isinstance(segment, dict)
    ]
    labels = {str(label) for label in (avatar_speaker_labels or [])}
    if not labels:
        from src.anubis.utils.utility import _select_dominant_speaker_segments

        selection = _select_dominant_speaker_segments(
            segments, allow_single_speaker=True
        )
        if selection is None:
            return diarization
        labels = {selection[0]}
    for segment in segments:
        if str(segment.get("speaker") or "unknown") in labels:
            segment["speaker"] = known_speaker_label
    return {**diarization, "segments": segments}


async def _learn_motion_from_video(
    context: Any,
    store: Any,
    *,
    user_id: str,
    assistant_id: str,
    media_type: str,
    payload_uri: str,
    filename: str | None,
    turns: list,
) -> None:
    """Wireframe an uploaded video and fold how the person moves into the avatar.

    Video only: every other media type returns at once. This is a further
    analysis beside the transcript, the voice clips and the psychological
    findings, and like them it must never fail the upload. Frames are
    landmarked in a worker thread with the same models the browser runs; each
    window's sample frame is compared with the avatar's reference image
    before the window is attributed (``src/anubis/utils/motion/identity.py``),
    so footage of somebody else teaches nothing.
    """
    if media_type != "video" or not payload_uri:
        return
    flag = str(getattr(context, "motion_learning_enabled", None) or "true").strip().lower()
    if flag not in ("1", "true", "yes", "on"):
        return
    from src.anubis.utils.motion.repository import (
        SOURCE_UPLOADED_VIDEO,
        get_motion_repository,
    )

    repository = get_motion_repository()
    if repository is None:
        return
    try:
        import os
        import tempfile

        from src.anubis.utils.media_generation.reference_image import (
            read_reference_image,
        )
        from src.anubis.utils.motion.identity import verify_identity
        from src.anubis.utils.motion.service import record_motion_window
        from src.anubis.utils.motion.video_tracks import extract_motion_windows
        from src.anubis.utils.utility import _decode_base64_media_payload

        reference = await read_reference_image(store, user_id, assistant_id)
        reference_uri = str((reference or {}).get("reference_image_data") or "")
        if not reference_uri:
            logger.info("Motion analysis skipped for %s: the avatar has no reference image", assistant_id)
            return
        speech = [
            {"start": float(turn["start"]), "end": float(turn["end"]), "kind": "speaking"}
            for turn in (turns or [])
            if turn.get("is_target") and turn.get("start") is not None and turn.get("end") is not None
        ]
        raw = _decode_base64_media_payload(payload_uri)
        suffix = os.path.splitext(filename or "")[1] or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(raw)
            path = handle.name
        try:
            windows = await asyncio.to_thread(
                extract_motion_windows, path, context,
                source_document_name=filename, speech=speech,
            )
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        recorded = 0
        for extracted in windows:
            verdict = await verify_identity(
                source=SOURCE_UPLOADED_VIDEO,
                user_id=user_id,
                assistant_id=assistant_id,
                is_personal_avatar=False,
                camera_facing=None,
                reference_image_data_uri=reference_uri,
                frame_data_uri=extracted.sample_frame_data_uri,
                minimum_confidence=float(getattr(context, "motion_identity_min_confidence", 0.8) or 0.8),
                reverify_seconds=float(getattr(context, "motion_identity_reverify_seconds", 600.0) or 600.0),
            )
            if not verdict.accepted:
                logger.info(
                    "Motion window at %.0fs of %s not attributed to %s: %s",
                    extracted.start_seconds, filename, assistant_id, verdict.reason,
                )
                continue
            extracted.window.identity_confidence = verdict.confidence
            await record_motion_window(
                repository, context, user_id=user_id, assistant_id=assistant_id, window=extracted.window
            )
            recorded += 1
        logger.info("Motion analysis of %s: %d of %d windows attributed to %s", filename, recorded, len(windows), assistant_id)
    except Exception as motion_error:  # noqa: BLE001 - never fail the upload
        logger.warning("Motion analysis skipped for %s: %s", assistant_id, motion_error)


async def _collect_voice_clips_from_target_turns(
    context: Any,
    config: Any,
    *,
    user_id: str,
    assistant_id: str,
    media_type: str,
    payload_uri: str,
    filename: str | None,
    turns: list,
) -> None:
    """Cut the avatar's own turns from an ordinary upload into the corpus."""
    if not payload_uri:
        return
    from src.anubis.utils.media_assets import get_media_asset_repository
    from src.anubis.utils.voice.clips import cut_target_turns_to_mp3_data_uri
    from src.anubis.utils.voice.corpus import (
        active_instant_voice_id,
        add_voice_clip,
        voice_configured,
    )

    repository = get_media_asset_repository()
    if repository is None or not voice_configured(context):
        return
    if not any(turn.get("is_target") for turn in turns or []):
        return
    try:
        if media_type == "video":
            audio_uri, _audio_name = await asyncio.to_thread(
                extract_video_audio_b64, payload_uri, filename
            )
        else:
            audio_uri = payload_uri
        clip_uri, seconds = await cut_target_turns_to_mp3_data_uri(audio_uri, turns)
        if not clip_uri or seconds <= 0:
            return
        record = await add_voice_clip(
            repository,
            context,
            user_id=user_id,
            assistant_id=assistant_id,
            audio_data_uri=clip_uri,
            duration_seconds=seconds,
            source="media_upload",
            source_document_name=filename,
            is_personal_avatar=_assistant_is_personal_avatar(config),
            avatar_name=_assistant_name(config),
        )
        _emit_media_progress(
            "voice_clip_collected",
            seconds=seconds,
            collected_seconds=float(record.get("collected_seconds") or 0.0),
        )
        if active_instant_voice_id(record, context):
            _emit_media_progress("instant_clone_created")
    except Exception as clip_error:  # noqa: BLE001 - never fail the upload
        logger.warning(
            "Voice clip collection skipped for %s: %s", assistant_id, clip_error
        )


def _namespace_for(source: str) -> str:
    """Deterministic store key for a media source.

    Mirrors ``webapp._namespace_safe_formatted_filename`` (uuid5 over NAMESPACE_URL)
    so child keys computed here line up with the top-level keys the upload endpoint
    records — required for the skip/dedup set to match.
    """
    return str(uuid5(NAMESPACE_URL, source))


# ``nodes.py`` → ``utils`` → ``process_media_graph`` → ``subgraphs`` → ``src`` → repo root
_PROJECT_ROOT = Path(__file__).resolve().parents[4]


def _sanitize_for_filename(source: str, *, max_len: int = 120) -> str:
    """Make ``source`` (a filename or URL) safe to use as a single path component.

    Keep ``[A-Za-z0-9._-]``; replace everything else (path separators, URL
    punctuation, whitespace) with ``_`` and truncate to ``max_len``.
    """
    safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in (source or ""))
    safe = safe.strip("._-") or "source"
    return safe[:max_len]


def _write_dev_diarization_transcript(
    diar_response: dict,
    *,
    source: str,
    filename: Optional[str],
    assistant_id: Optional[str],
    runtime,
) -> None:
    """Dump the diarized transcript (labeled speakers) when ``DEV=TRUE`` (dev-only aid).

    Mirrors the ``_write_dev_system_prompt`` convention: gated on
    ``context.dev.upper() == "TRUE"``. Writes a clean, human-readable JSON view
    (speaker-labeled segments + full text) to
    ``<repo_root>/data/<assistant_id>/transcriptions/<source>_<timestamp>.json``.
    The large ``encoded_audio_base64`` blob is intentionally dropped. Never raises —
    a dev-artifact write must not break the upload pipeline.
    """
    try:
        context = getattr(runtime, "context", None) or GlobalContext()
        if str(getattr(context, "dev", "") or "").upper() != "TRUE":
            return

        out_dir = os.path.join(
            _PROJECT_ROOT, "data", str(assistant_id or "anonymous"), "transcriptions"
        )
        os.makedirs(out_dir, exist_ok=True)

        from time import time_ns

        out_path = os.path.join(
            out_dir, f"{_sanitize_for_filename(source)}_{time_ns()}.json"
        )

        payload = {
            "source": source,
            "filename": filename,
            "model": diar_response.get("model"),
            "duration": diar_response.get("duration"),
            "text": diar_response.get("text"),
            "segments": [
                {
                    "speaker": str(seg.get("speaker") or "unknown"),
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                    "text": seg.get("text"),
                }
                for seg in (diar_response.get("segments") or [])
                if isinstance(seg, dict)
            ],
        }

        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
        logger.info("dev diarization transcript written to: %s", out_path)
    except Exception:  # pragma: no cover - dev aid must never break processing
        logger.exception("failed to write dev diarization transcript")


from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime

from src.anubis.utils.classes.ReferenceDocumentClassificationClass import (
    ReferenceDocumentClassificationClass,
)
from src.anubis.utils.classes.URLDocumentLoaderClass import URLDocumentLoaderClass
from src.anubis.utils.context import GlobalContext
from src.anubis.utils.model import init_image_description_model, init_model
from src.anubis.utils.state import GlobalState
from src.anubis.utils.utility import (
    extract_user_id_assistant_id,
    extract_video_audio_b64,
    isolate_dominant_speaker_audio_b64,
    transcribe_audio,
    transcribe_audio_diarize,
    transcribe_video,
)
from src.subgraphs.process_media_graph.utils.helper_functions import (
    CLASSIFICATION_INPUT_CHAR_LIMIT,
    build_all_speakers_quote_documents,
    build_target_speech_identity_documents,
    coalesce_segments_by_speaker,
    merge_interleaved_fragments,
    process_dialogue_json_to_documents,
    process_nontarget_text_to_identity_documents,
    process_text_media_item_target_for_vectorstore,
    process_text_to_document,
)
from src.subgraphs.process_media_graph.utils.utility import (
    extract_personality_from_image,
)

_ALLOWED_STILL_IMAGE_MIMES = frozenset(
    {"image/jpeg", "image/png", "image/gif", "image/webp"}
)


def _normalize_declared_image_mime(ct: str) -> str:
    m = (ct or "").split(";")[0].strip().lower()
    return "image/jpeg" if m == "image/jpg" else m


def _full_data_uri_from_media_dict(media: Dict[str, Any]) -> str:
    """Full ``data:<mime>;base64,...`` string from webapp ``base64_encoded_str``."""
    return (media.get("base64_encoded_str") or "").strip()


def _decode_data_uri_base64_payload(data_uri: str) -> bytes:
    """Decode the base64 segment of an RFC 2397 data URI."""
    if not data_uri.startswith("data:") or "," not in data_uri:
        raise ValueError("Expected a data URI with a base64 payload")
    return base64.b64decode(data_uri.split(",", 1)[1])


def _is_full_image_data_uri(value: str) -> bool:
    """True if ``value`` is a complete ``data:image/...;base64,...`` string."""
    normalized = (value or "").strip()
    return normalized.startswith("data:image/") and ";base64," in normalized


def _is_full_audio_data_uri(value: str) -> bool:
    """True if ``value`` is a complete ``data:audio/...;base64,...`` string."""
    normalized = (value or "").strip()
    return normalized.startswith("data:audio/") and ";base64," in normalized


def _parse_json_lines_to_statements_payload(
    raw_text: str, filename: str
) -> Dict[str, Any]:
    """Parse JSON-Lines text (one JSON object per line) into the statements contract.

    Each parsed line object is expected to already be one avatar-identity
    statement — ``{"messages": [{"role": "assistant", "content": "..."}],
    "metadata": {...}}`` — so the lines are wrapped verbatim as
    ``{"statements": [<line>, ...]}``, the exact shape the JSON media handler in
    ``process_media_item_task`` already consumes. Unparsable or non-object lines
    are skipped with a warning rather than failing the file (mirrors the
    one-bad-item-must-not-abort-the-batch policy of media conversion).

    Raises ``ValueError`` when NO line parses to an object, so the caller's
    existing per-file error handling reports the file as unprocessable.
    """
    statements: List[Dict[str, Any]] = []
    skipped_line_count = 0
    for line_number, line in enumerate(raw_text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            line_object = json.loads(line)
        except json.JSONDecodeError as line_error:
            skipped_line_count += 1
            logger.warning(
                "Skipping unparsable JSON line %d in %s: %s",
                line_number,
                filename,
                line_error,
            )
            continue
        if isinstance(line_object, dict):
            statements.append(line_object)
        else:
            skipped_line_count += 1
            logger.warning(
                "Skipping non-object JSON line %d in %s", line_number, filename
            )
    if not statements:
        raise ValueError(
            f"{filename}: no line parsed to a JSON object; not a JSON-Lines file"
        )
    if skipped_line_count:
        logger.warning(
            "Parsed %s as JSON-Lines with %d line(s) skipped",
            filename,
            skipped_line_count,
        )
    return {"statements": statements}


def _parse_json_or_json_lines_upload(
    *, raw_text: str, filename: str, suffix: str
) -> Any:
    """Parse an uploaded ``.json`` / ``.jsonl`` file into the JSON media payload.

    ``.jsonl`` files are parsed line-by-line into the ``{"statements": [...]}``
    contract. ``.json`` files are parsed as one document first; when that fails
    with ``Extra data`` (the signature of concatenated per-line objects saved
    under a ``.json`` name) the JSON-Lines parse is retried as a fallback.
    """
    if suffix == ".jsonl":
        return _parse_json_lines_to_statements_payload(raw_text, filename)
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        return _parse_json_lines_to_statements_payload(raw_text, filename)


async def process_uploaded_files_and_label_media_type(
    state: GlobalState,
    runtime: Runtime[GlobalContext],
    config: RunnableConfig,
    store: BaseStore,
) -> Dict[str, Any]:
    """
    Convert FastAPI UploadFile objects into standardized media format.
    This is the entry point for direct file uploads (not from messages).
    """

    logger.info(f"Process uploaded files NODE")
    user_id, assistant_id = await extract_user_id_assistant_id(config)

    media_files = state.get("media_files", [])

    if not media_files:
        logger.info("No media files to process")
        return {"media_list": []}

    logger.info(f"Processing {len(media_files)} uploaded files")

    media_list = []

    for file_data in media_files:
        try:
            file_start_idx = len(media_list)
            filename = file_data.get("filename", "unknown")
            suffix = Path(filename).suffix
            content_type = file_data.get("content_type", "")
            file_bytes = file_data.get("content")
            user_id = file_data.get("user_id")
            assistant_id = file_data.get("assistant_id")
            reference_image = file_data.get("reference_image")
            reference_audio = file_data.get("reference_audio")
            # Set only by the deep-research acquisition. It travels with the
            # entry so the store write can refuse to overwrite a portrait the
            # creator uploaded while the research was running.
            bootstrap_reference = file_data.get("bootstrap_reference", False)
            reference_source_url = file_data.get("reference_source_url")
            create_reference_media_from_playlist = file_data.get(
                "create_reference_media_from_playlist", False
            )
            namespace_filename = file_data.get("namespace_filename")

            logger.info(f"Processing file: {filename} ({content_type})")

            full_payload_uri = _full_data_uri_from_media_dict(file_data)

            image_url_remote = (file_data.get("image_url") or "").strip()
            if image_url_remote:
                mime = _normalize_declared_image_mime(content_type)
                if mime not in _ALLOWED_STILL_IMAGE_MIMES:
                    logger.warning(
                        "Skipping remote image with disallowed MIME %s", mime
                    )
                    continue
                entry: Dict[str, Any] = {
                    "type": "image_url",
                    "image_url": {"url": image_url_remote},
                    "metadata": {
                        "filename": filename,
                        "content_type": mime,
                        "size": 0,
                        "user_id": user_id,
                        "assistant_id": assistant_id,
                        "reference_image": reference_image,
                        "bootstrap_reference": bootstrap_reference,
                        "reference_source_url": reference_source_url,
                        "namespace_filename": namespace_filename,
                    },
                }
                if full_payload_uri:
                    entry["base64_encoded_str"] = full_payload_uri
                media_list.append(entry)
                continue

            audio_url_remote = (file_data.get("audio_url") or "").strip()
            if audio_url_remote:
                mime = content_type.split(";")[0].strip().lower()
                if not mime.startswith("audio/"):
                    logger.warning("Skipping remote audio with non-audio MIME %s", mime)
                    continue
                entry = {
                    "type": "audio",
                    "audio_url": {"url": audio_url_remote},
                    "metadata": {
                        "filename": filename,
                        "content_type": mime,
                        "size": 0,
                        "user_id": user_id,
                        "assistant_id": assistant_id,
                        "reference_audio": reference_audio,
                        "create_reference_media_from_playlist": create_reference_media_from_playlist,
                        "namespace_filename": namespace_filename,
                    },
                }
                if full_payload_uri:
                    entry["base64_encoded_str"] = full_payload_uri
                media_list.append(entry)
                continue

            video_url_remote = (file_data.get("video_url") or "").strip()
            if video_url_remote:
                mime = content_type.split(";")[0].strip().lower()
                if not mime.startswith("video/"):
                    logger.warning("Skipping remote video with non-video MIME %s", mime)
                    continue
                entry = {
                    "type": "video",
                    "video_url": {"url": video_url_remote},
                    "metadata": {
                        "filename": filename,
                        "content_type": mime,
                        "size": 0,
                        "user_id": user_id,
                        "assistant_id": assistant_id,
                        "reference_audio": reference_audio,
                        "create_reference_media_from_playlist": create_reference_media_from_playlist,
                        "namespace_filename": namespace_filename,
                    },
                }
                if full_payload_uri:
                    entry["base64_encoded_str"] = full_payload_uri
                media_list.append(entry)
                continue

            page_url_remote = (file_data.get("page_url") or "").strip()
            if page_url_remote:
                mime = content_type.split(";")[0].strip().lower()
                url_metadata = {
                    "filename": filename,
                    "content_type": mime,
                    "size": 0,
                    "user_id": user_id,
                    "assistant_id": assistant_id,
                    "create_reference_media_from_playlist": create_reference_media_from_playlist,
                    "namespace_filename": namespace_filename,
                }
                # Carry playlist context when the upload endpoint expanded a
                # playlist into one page_url entry per video (each its own child
                # job). _expand_url_media_item stamps these onto the produced
                # Documents so /list_avatar_documents groups each video under its
                # playlist and a whole-playlist delete can target them.
                for playlist_key in (
                    "playlist_url",
                    "playlist_namespace_filename",
                    "playlist_title",
                    "video_title",
                    "url_kind",
                    # An address found by walking an index page carries the
                    # index page the address was found on, so the text of the
                    # address is verified against the avatar before routing.
                    "discovered_by_index_page_crawl",
                    "index_page_url",
                ):
                    playlist_value = file_data.get(playlist_key)
                    if playlist_value is not None:
                        url_metadata[playlist_key] = playlist_value
                entry = {
                    "type": "url",
                    "url": page_url_remote,
                    "metadata": url_metadata,
                }
                if full_payload_uri:
                    entry["base64_encoded_str"] = full_payload_uri
                media_list.append(entry)
                continue

            # Log files are captured verbatim as a single reference document
            # (no classification, no chunking), regardless of the declared
            # content type the client sent for the ``.log`` upload.
            if suffix.lower() == ".log":
                if full_payload_uri:
                    log_text = _decode_data_uri_base64_payload(full_payload_uri).decode(
                        "utf-8", errors="replace"
                    )
                else:
                    log_text = (file_bytes or b"").decode("utf-8", errors="replace")
                media_list.append(
                    {
                        "type": "log",
                        "content": log_text,
                        "metadata": {
                            "filename": filename,
                            "content_type": content_type,
                            "size": len(file_bytes or b""),
                            "user_id": user_id,
                            "assistant_id": assistant_id,
                            "namespace_filename": namespace_filename,
                        },
                    }
                )
                continue

            # Determine media type and convert to standardized format
            if content_type.startswith("image/"):
                mime = _normalize_declared_image_mime(content_type)
                if mime not in _ALLOWED_STILL_IMAGE_MIMES:
                    logger.warning("Skipping image with disallowed MIME %s", mime)
                    continue
                payload_uri = full_payload_uri
                if not payload_uri:
                    if not file_bytes:
                        logger.warning(
                            "Skipping image %s: no base64_encoded_str or bytes",
                            filename,
                        )
                        continue
                    payload_uri = (
                        f"data:{mime};base64,"
                        f"{base64.b64encode(file_bytes).decode('ascii')}"
                    )
                media_list.append(
                    {
                        "type": "image",
                        "base64_encoded_str": payload_uri,
                        "metadata": {
                            "filename": filename,
                            "content_type": mime,
                            "size": len(file_bytes or b""),
                            "user_id": user_id,
                            "assistant_id": assistant_id,
                            "reference_image": reference_image,
                            "bootstrap_reference": bootstrap_reference,
                            "reference_source_url": reference_source_url,
                            "namespace_filename": namespace_filename,
                        },
                    }
                )

            elif content_type.startswith("audio/"):
                mime = content_type.split(";")[0].strip().lower()
                payload_uri = full_payload_uri
                if not payload_uri:
                    if not file_bytes:
                        logger.warning(
                            "Skipping audio %s: no base64_encoded_str or bytes",
                            filename,
                        )
                        continue
                    payload_uri = (
                        f"data:{mime};base64,"
                        f"{base64.b64encode(file_bytes).decode('ascii')}"
                    )
                media_list.append(
                    {
                        "type": "audio",
                        "base64_encoded_str": payload_uri,
                        "metadata": {
                            "filename": filename,
                            "content_type": content_type,
                            "size": len(file_bytes or b""),
                            "user_id": user_id,
                            "assistant_id": assistant_id,
                            "reference_audio": reference_audio,
                            "create_reference_media_from_playlist": create_reference_media_from_playlist,
                            "namespace_filename": namespace_filename,
                        },
                    }
                )

            elif content_type.startswith("video/"):
                mime = content_type.split(";")[0].strip().lower()
                payload_uri = full_payload_uri
                if not payload_uri:
                    if not file_bytes:
                        logger.warning(
                            "Skipping video %s: no base64_encoded_str or bytes",
                            filename,
                        )
                        continue
                    payload_uri = (
                        f"data:{mime};base64,"
                        f"{base64.b64encode(file_bytes).decode('ascii')}"
                    )
                media_list.append(
                    {
                        "type": "video",
                        "base64_encoded_str": payload_uri,
                        "metadata": {
                            "filename": filename,
                            "content_type": content_type,
                            "size": len(file_bytes or b""),
                            "user_id": user_id,
                            "reference_audio": reference_audio,
                            "create_reference_media_from_playlist": create_reference_media_from_playlist,
                            "assistant_id": assistant_id,
                            "namespace_filename": namespace_filename,
                        },
                    }
                )

            elif content_type in [
                "text/plain",
                "application/json",
                "text/markdown",
                "application/octet-stream",
                "text/csv",
            ]:
                # Handle text files — prefer webapp base64_encoded_str (full data URI)
                if suffix == ".txt":
                    if full_payload_uri:
                        text_content = _decode_data_uri_base64_payload(
                            full_payload_uri
                        ).decode("utf-8", errors="replace")
                    else:
                        text_content = file_bytes.decode("utf-8")
                    media_list.append(
                        {
                            "type": "text",
                            "content": text_content,
                            "metadata": {
                                "filename": filename,
                                "content_type": content_type,
                                "size": len(file_bytes or b""),
                                "user_id": user_id,
                                "assistant_id": assistant_id,
                                "namespace_filename": namespace_filename,
                            },
                        }
                    )
                elif suffix == ".log":
                    if full_payload_uri:
                        text_content = _decode_data_uri_base64_payload(
                            full_payload_uri
                        ).decode("utf-8", errors="replace")
                    else:
                        text_content = file_bytes.decode("utf-8", errors="replace")
                    media_list.append(
                        {
                            "type": "log",
                            "content": text_content,
                            "metadata": {
                                "filename": filename,
                                "content_type": content_type,
                                "size": len(file_bytes or b""),
                                "user_id": user_id,
                                "assistant_id": assistant_id,
                                "namespace_filename": namespace_filename,
                            },
                        }
                    )
                elif suffix == ".json" or suffix == ".jsonl":
                    if full_payload_uri:
                        raw = _decode_data_uri_base64_payload(full_payload_uri).decode(
                            "utf-8"
                        )
                    else:
                        raw = file_bytes.decode("utf-8")
                    text_content = _parse_json_or_json_lines_upload(
                        raw_text=raw, filename=filename, suffix=suffix
                    )
                    media_list.append(
                        {
                            "type": "json",
                            "content": text_content,
                            "metadata": {
                                "filename": filename,
                                "content_type": content_type,
                                "size": len(file_bytes or b""),
                                "user_id": user_id,
                                "assistant_id": assistant_id,
                                "namespace_filename": namespace_filename,
                            },
                        }
                    )
                else:  # handle markdown
                    if full_payload_uri:
                        text_content = _decode_data_uri_base64_payload(full_payload_uri)
                    else:
                        text_content = file_bytes
                    media_list.append(
                        {  # if content_type is application_json, then the type needs to be json
                            "type": content_type.split("/")[-1]
                            if content_type.split("/")[-1] != ""
                            else "text",
                            "content": text_content,
                            "metadata": {
                                "filename": filename,
                                "content_type": content_type,
                                "size": len(file_bytes or b""),
                                "user_id": user_id,
                                "assistant_id": assistant_id,
                                "namespace_filename": namespace_filename,
                            },
                        }
                    )

            elif content_type == "application/pdf":
                if full_payload_uri:
                    pdf_bytes = _decode_data_uri_base64_payload(full_payload_uri)
                elif file_bytes:
                    pdf_bytes = file_bytes
                else:
                    logger.warning(
                        "Skipping PDF %s: no base64_encoded_str or bytes", filename
                    )
                    continue
                media_list.append(
                    {
                        "type": "pdf",
                        "base64_encoded_str": full_payload_uri or "",
                        "bytes": pdf_bytes,
                        "metadata": {
                            "filename": filename,
                            "content_type": content_type,
                            "size": len(pdf_bytes),
                            "user_id": user_id,
                            "assistant_id": assistant_id,
                            "namespace_filename": namespace_filename,
                        },
                    }
                )

            else:
                logger.warning(f"Unsupported content type: {content_type}")
                continue

        except Exception as e:
            logger.error(f"Error processing file {filename}: {e}")
            continue
        finally:
            if bool(file_data.get("reference_media", False)):
                for entry in media_list[file_start_idx:]:
                    entry.setdefault("metadata", {})["reference_media"] = True

    logger.info(f"Converted {len(media_list)} files to media format")
    _emit_media_progress("labeling", total=len(media_list))

    return {"media_list": media_list, "media_files": []}


async def analyze_documents(
    state: GlobalState,
    runtime: Runtime[GlobalContext],
    config: RunnableConfig,
    store: BaseStore,
) -> Dict[str, Any]:
    """Fan registered analyzers out over queued docs in parallel; merge results.

    For every ``analysis_acceptable`` Document, run each applicable analyzer
    from :data:`ANALYSIS_SCAFFOLD_RUNNERS`. The default analyzer set comes from
    ``default_scaffolds_for_document`` — chosen from the document's
    ``classified_situation`` so a document only pays for the analyzers its kind
    can actually support — and a Document overrides that choice by listing
    analyzer keys in ``metadata["analysis_scaffolds"]``. Every analyzer produces
    ``analysis``-namespace Documents which are merged into the vector-store
    index batch so ``index_docs`` persists them alongside the source docs.

    To add a feature, register one analyzer in
    ``src/anubis/utils/analysis/analysis_methods.py`` — no change is needed
    here.
    """
    # Kill switch: skip the whole analysis fan-out (OCEAN, emotional triggers,
    # standardized questions, narrative analyzers) when disabled. Documents are
    # still indexed via the direct convert->index_docs edge; only the analysis
    # branch is short-circuited. Clearing the queue keeps state consistent.
    if (GlobalContext().enable_document_analysis or "FALSE").upper() != "TRUE":
        logger.info(
            "analyze_documents: disabled via ENABLE_DOCUMENT_ANALYSIS; skipping"
        )
        return {
            "documents_to_be_analyzed_for_context_storage_and_prompt_injection_of_assistant": "delete"
        }

    from src.anubis.utils.analysis.analysis_methods import (
        ANALYSIS_SCAFFOLD_RUNNERS,
        default_scaffolds_for_document,
    )

    queue: List[Document] = list(
        state.get(
            "documents_to_be_analyzed_for_context_storage_and_prompt_injection_of_assistant",
        )
        or []
    )
    if not queue:
        logger.info("analyze_documents: empty queue; skipping")
        return {}

    # Build (label, coroutine) pairs across docs × analyzers, then run them all
    # concurrently in a single gather.
    labels: List[str] = []
    coros = []
    for doc in queue:
        # The default analyzer set is chosen from the document's kind rather than
        # being the whole registry: running every analyzer on every document is
        # what made this branch too expensive to leave switched on. A document
        # still narrows or widens the choice with metadata["analysis_scaffolds"].
        scaffolds = default_scaffolds_for_document(doc)
        for name in scaffolds:
            runner = ANALYSIS_SCAFFOLD_RUNNERS.get(name)
            if runner is None:
                logger.warning(
                    "analyze_documents: unknown analyzer %r (filename=%s); skipping",
                    name,
                    doc.metadata.get("filename", ""),
                )
                continue
            labels.append(name)
            coros.append(runner(doc))

    analyzed_documents: List[Document] = []
    if coros:
        results = await asyncio.gather(*coros, return_exceptions=True)
        for name, result in zip(labels, results):
            if isinstance(result, Exception):
                logger.warning(
                    "analyze_documents: analyzer %r failed: %s; continuing",
                    name,
                    result,
                )
                continue
            if result:
                analyzed_documents.extend(result)

    return {
        "documents_to_be_analyzed_for_context_storage_and_prompt_injection_of_assistant": "delete",
        "vectorstore_documents_to_be_indexed": analyzed_documents,
    }


async def convert_media_list_to_text_document(
    state: GlobalState,
    runtime: Runtime[GlobalContext],
    store: BaseStore,
    config: RunnableConfig,
) -> Dict[str, Any]:
    """
    Media type in media list is determined at this point:
    Convert the media in a list of one or more media to text in parallel.
    media items must have user_id and assistant_id as metadata.
    Exptected format:
    [
        {
            "type": "MEDIA_TYPE",
            "base64_encoded_str": "full data URI for binary media (when applicable)",
            "content": "text / structured content for text and json types",
            "metadata":{
                fields may include mime-type or the metadata may not exists at all
                }
        },
        ...
    ]
    I want to keep the media in a list and queue tasks for each item in the list
    then I want to execute those tasks in parallel and update the final state
    with the list of text Documents from the media:
    async def determine_media_type(state: GlobalState, context: GlobalContext, media_list: List[Dict]):
    """

    logging.info(f"DETERMINE_MEDIA_TYPE NODE")

    media_list = state.get("media_list", [])

    if not media_list:
        logger.info(f"No Media to process")
        return {"media_list": []}

    # namespace_filename values already indexed for this avatar. Items whose key
    # is present are skipped (top-level here; expanded playlist/linktree children
    # inside _expand_url_media_item) so a re-upload doesn't reprocess hundreds of
    # already-stored files. Populated by the upload endpoint.
    existing_namespaces: set = set(state.get("existing_namespaces") or [])

    # Drop top-level items already indexed before doing any work.
    #
    # A reference image or a reference audio clip is exempt. Those two uploads
    # DESIGNATE the avatar's portrait and voice sample rather than adding source
    # material, and designating is a replacement: the item is written to
    # (user_id, assistant_id, "reference_image" | "reference_audio") keyed by the
    # assistant, so a new one takes the place of the old one. Skipping it as
    # already-indexed made setting the portrait from a file whose name this avatar
    # had already seen do nothing at all while the job still reported success, and
    # the caller reading the portrait back afterwards then got the OLD image with
    # no way to tell a silently skipped upload from one that never took effect.
    to_process: list = []
    for media_item in media_list:
        item_metadata = media_item.get("metadata", {}) or {}
        ns = item_metadata.get("namespace_filename")
        designates_reference_asset = bool(
            item_metadata.get("reference_image") or item_metadata.get("reference_audio")
        )
        if ns and ns in existing_namespaces and not designates_reference_asset:
            _emit_media_progress(
                "skipped_existing",
                filename=item_metadata.get("filename"),
                namespace_filename=ns,
            )
            continue
        to_process.append(media_item)

    skipped_count = len(media_list) - len(to_process)
    total_items = len(to_process)
    logger.info(
        "Processing %d media items (%d skipped as already indexed)",
        total_items,
        skipped_count,
    )
    _emit_media_progress("converting_started", total=total_items, skipped=skipped_count)

    # Per-item / batch identity passed by the upload orchestrator. Stamped onto
    # every produced Document below so a per-item or batch cancel can delete
    # exactly the rows this run wrote (including expanded playlist children).
    try:
        configurable = (config or {}).get("configurable", {}) or {}
    except Exception:
        configurable = {}
    item_job_id = configurable.get("item_job_id")
    master_job_id = configurable.get("master_job_id")

    # Bound how many items convert in parallel (OpenAI diarization / yt_dlp /
    # web fetches) so a big playlist or batch upload can't exhaust rate limits or
    # memory. The same semaphore is threaded through URL expansion so the cap is
    # global across the whole recursion. When part of a batch, reuse the batch's
    # shared limiter (registered by run_batch_media_job, keyed by master_job_id) so
    # every item — and every playlist child — draws from one global pool of slots
    # instead of N independent per-item pools. See media_processing_concurrency.
    concurrency = max(1, GlobalContext().media_processing_concurrency)
    semaphore = None
    if master_job_id:
        try:
            from src.api.media_jobs import get_batch_semaphore

            semaphore = get_batch_semaphore(master_job_id)
        except Exception:  # pragma: no cover - registry import must never break work
            semaphore = None
    if semaphore is None:
        semaphore = asyncio.Semaphore(concurrency)

    async def _convert_one(index: int, media_item: Dict[str, Any]) -> List[Document]:
        _emit_media_progress(
            "converting",
            current=index + 1,
            total=total_items,
            filename=media_item.get("metadata", {}).get("filename")
            or media_item.get("filename"),
        )
        try:
            return await process_media_item_task(
                media_item,
                runtime,
                config,
                store,
                existing_namespaces=existing_namespaces,
                semaphore=semaphore,
            )
        except Exception as exc:  # noqa: BLE001 - one bad item must not abort the batch
            logger.exception("Media item processing crashed: %s", exc)
            return [
                Document(
                    page_content=f"[Error processing media: {exc}]",
                    metadata={
                        "status": "error",
                        "error": str(exc),
                        "filename": media_item.get("metadata", {}).get("filename"),
                    },
                )
            ]

    # Process every item in parallel; collect results and per-item errors without
    # aborting the batch (partial success — one failed video shouldn't sink a
    # 300-item playlist). Errors are surfaced as media_progress events + summary.
    all_documents: list = []
    processing_errors: list[str] = []
    results = await asyncio.gather(
        *(_convert_one(i, item) for i, item in enumerate(to_process))
    )
    for docs in results:
        for doc in docs:
            status = doc.metadata.get("status", "")
            if status == "error":
                error = doc.metadata.get("error", "")
                filename = doc.metadata.get("filename", "")
                processing_errors.append(f"{filename}: {error or 'unknown'}")
                logger.warning("Error processing media: %s %s", filename, error)
                _emit_media_progress(
                    "item_error", filename=filename, error=error or "unknown"
                )
            elif status in ("rejected", "needs_review"):
                # The text of the item was verified against the avatar and is
                # not a source for the avatar (or the verification could not
                # decide). Nothing of the item is indexed; the media job
                # reports the item with the reason.
                _emit_media_progress(
                    "item_rejected" if status == "rejected" else "item_needs_review",
                    filename=doc.metadata.get("filename", ""),
                    source_relation_to_avatar=doc.metadata.get(
                        "source_relation_to_avatar"
                    ),
                    reason=doc.metadata.get("reason", ""),
                )
            else:
                # Backstop for every conversion path: the raw page markup of a
                # web page is never written to the store with a document.
                doc.metadata.pop("raw_html", None)
                all_documents.append(doc)

    _emit_media_progress(
        "converting_complete",
        total=total_items,
        skipped=skipped_count,
        errors=len(processing_errors),
        indexed=len(all_documents),
    )

    # Stamp batch/item identity onto every produced Document so it is persisted
    # under value.document.kwargs.metadata at index time — this is the key a
    # per-item or batch cancel deletes by (covers playlist children, whose
    # namespace_filename differs from the top-level item's).
    if item_job_id or master_job_id:
        for doc in all_documents:
            try:
                if item_job_id:
                    doc.metadata["item_job_id"] = item_job_id
                if master_job_id:
                    doc.metadata["master_job_id"] = master_job_id
            except Exception:  # pragma: no cover - metadata must never break work
                pass

    # Identify Vector Store formatted documents
    # NOTE This contains only information from the target speaker or about the target speaker
    vector_store_document_list_formatted = [
        doc
        for doc in all_documents
        if doc.metadata.get("vectorstore_acceptable", False) is True
    ]

    # # Analysis list (needs a node)
    # These documents have been formatted for analysis but have not yet been analyzed.
    # NOTE: Using non-target information will indicate triggers or responses. This information must not be lost. For analysis, keep both the User and other speakers but focus on the target.

    analysis_document_list_formatted = [
        doc
        for doc in all_documents
        if doc.metadata.get("analysis_acceptable", False) == True
    ]

    # # Adapter list (needs a node)
    # documents_to_be_processed_for_adapter_training: List[Sequence[Document]] UPDATED RETURN VALUES IN RETURN processed into adapter training format and uploaded to storage

    adapter_document_list_formatted = [
        doc
        for doc in all_documents
        if doc.metadata.get("adapter_acceptable", False) == True
    ]

    return {
        "vectorstore_documents_to_be_indexed": vector_store_document_list_formatted,
        "documents_to_be_analyzed_for_context_storage_and_prompt_injection_of_assistant": analysis_document_list_formatted,
        "documents_to_be_processed_for_adapter_training": adapter_document_list_formatted,
        "media_list": [],  # Clear processed media list in the state
    }


async def record_speech_api_usage(
    speech_response: Optional[Dict[str, Any]],
    config: Optional[RunnableConfig],
    user_id: Optional[str],
    assistant_id: Optional[str],
) -> None:
    """Record what one transcription or diarization call cost.

    The speech endpoints call the OpenAI client directly rather than through a
    LangChain model, so the recorder attached in ``init_model`` never sees them
    and they have to report themselves. They are worth reporting: diarizing the
    audio is the single largest charge a media upload makes — $5.79 of one
    account's $9.05 day on 2026-09-17, against the $0 the upload recorded.

    ``transcribe_audio`` and ``transcribe_audio_diarize`` both return the cost
    and, for diarization, the token counts they were billed on. Best-effort: a
    failure here must never fail the upload.
    """
    if not speech_response:
        return
    try:
        from src.anubis.utils.billing.metering import persist_api_metrics_row

        configurable = (config or {}).get("configurable", {}) or {}
        prompt_tokens = int(speech_response.get("input_tokens") or 0)
        completion_tokens = int(speech_response.get("output_tokens") or 0)
        await persist_api_metrics_row(
            None,
            inference_type=str(
                speech_response.get("inference_type") or "transcription"
            ),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=int(
                speech_response.get("total_tokens")
                or (prompt_tokens + completion_tokens)
            ),
            cost_usd=float(speech_response.get("total_cost") or 0.0),
            latency_ms=float(speech_response.get("latency_ms") or 0.0),
            user_id=user_id,
            assistant_id=assistant_id,
            model_name=speech_response.get("model"),
            media_job_id=configurable.get("media_job_id"),
        )
    except Exception as recording_error:  # noqa: BLE001 - accounting is never fatal
        logger.warning(
            "Could not record a speech call's usage for %s: %s",
            assistant_id,
            recording_error,
        )


async def process_media_item_task(
    media_item: Dict[str, Any],
    runtime: Runtime[GlobalContext],
    config: RunnableConfig,
    store: BaseStore,
    *,
    existing_namespaces: Optional[set] = None,
    semaphore: Optional["asyncio.Semaphore"] = None,
) -> List[Document]:
    """Task: Convert a single media item to a list of Documents.

    ``existing_namespaces`` / ``semaphore`` thread the skip-set and the global
    concurrency limit through the recursion (URL items expand into children that
    re-enter this function). URL items are expansion *coordinators*: they must not
    hold a semaphore slot while awaiting their children, or the bounded pool would
    deadlock — so they are delegated to ``_expand_url_media_item`` which takes a
    slot only around the heavy ``loader.load()`` call. Every other (leaf) media
    type holds a slot for the duration of its conversion work below.
    """

    logger.info(f"process_media_item_task entry")

    media_type = media_item.get("type", "")

    metadata = media_item.get("metadata", {})

    user_id = metadata.get("user_id", "")
    assistant_id = metadata.get("assistant_id", "")

    logger.info(f"extracted user_id: {user_id}")
    logger.info(f"extracted assistant_id: {assistant_id}")

    filename = media_item["metadata"]["filename"]
    logger.info(f"Processing file: {filename}")
    namespace_filename = metadata.get("namespace_filename")
    if not namespace_filename:
        raise Exception(f"namespace_filename is required for media item: {media_item}")

    # URL items expand into children and must not hold a concurrency slot while
    # awaiting them (see docstring). Delegate before taking the leaf semaphore.
    if media_type == "url":
        return await _expand_url_media_item(
            media_item,
            runtime,
            config,
            store,
            url=(media_item.get("url") or "").strip(),
            filename=filename,
            namespace_filename=namespace_filename,
            user_id=user_id,
            assistant_id=assistant_id,
            existing_namespaces=existing_namespaces,
            semaphore=semaphore,
        )

    # Leaf media types: hold a concurrency slot for the duration of the (heavy)
    # conversion so a large batch/playlist can't fan out unboundedly.
    leaf_acquired = False
    if semaphore is not None:
        await semaphore.acquire()
        leaf_acquired = True
    try:
        if media_type in ("image", "image_url"):
            reference_image = metadata.get("reference_image", False)

            full_uri = _full_data_uri_from_media_dict(media_item)

            if reference_image:
                if not _is_full_image_data_uri(full_uri):
                    return [
                        Document(
                            page_content=(
                                "[Reference image requires media_item.base64_encoded_str "
                                "as the full data:image/...;base64,... string from upstream]"
                            ),
                            metadata={
                                "status": "error",
                                "error": "missing_reference_image_data_uri",
                                "filename": filename,
                            },
                        )
                    ]
                image_source = full_uri
            else:
                image_source = ""
                if full_uri:
                    image_source = full_uri
                elif media_type == "image_url":
                    url = (media_item.get("image_url") or {}).get("url", "").strip()
                    if not url:
                        return [
                            Document(
                                page_content="[Empty image URL]",
                                metadata={
                                    "status": "error",
                                    "error": "empty_url",
                                    "filename": filename,
                                },
                            )
                        ]
                    image_source = url
                elif "image_url" in media_item:
                    url = (media_item.get("image_url") or {}).get("url", "").strip()
                    image_source = url
                else:
                    return [
                        Document(
                            page_content="[Unsupported image payload]",
                            metadata={
                                "status": "error",
                                "error": "missing_image_data",
                                "filename": filename,
                            },
                        )
                    ]

            if bool(metadata.get("reference_media")):
                from src.anubis.utils.classes.ImageDescriptionClass import (
                    ImageDescriptionClass,
                )
                from src.subgraphs.process_media_graph.utils.helper_functions import (
                    store_explicit_reference_media_documents,
                )

                described = await ImageDescriptionClass().describe(
                    image_source, filename
                )
                description_text = (described.get("description") or "").strip()
                if not description_text:
                    return [
                        Document(
                            page_content="[Reference media image produced no readable text]",
                            metadata={
                                "status": "error",
                                "error": "empty_reference_media_image",
                                "filename": filename,
                                "namespace_filename": namespace_filename,
                            },
                        )
                    ]
                return await store_explicit_reference_media_documents(
                    media_item={
                        "type": "text",
                        "content": description_text,
                        "metadata": {
                            "filename": filename,
                            "user_id": user_id,
                            "assistant_id": assistant_id,
                            "source": "reference_media_image",
                            "image_filename": filename,
                            "namespace_filename": namespace_filename,
                            "reference_media": True,
                        },
                    },
                    user_id=user_id,
                    assistant_id=assistant_id,
                    namespace_filename=namespace_filename,
                )

            doc = await extract_personality_from_image(
                image_data=image_source,
                filename=filename,
                store=store,
                user_id=user_id,
                assistant_id=assistant_id,
                context=runtime.context,
                reference_image=reference_image,
            )

            doc.metadata.update(
                {
                    "user_id": user_id,
                    "assistant_id": assistant_id,
                    "created_at": datetime.now(tz=timezone.utc).isoformat(),
                    "processing_task_id": str(uuid4()),
                    "reference_image": reference_image,
                    "filename": filename,
                    "analysis_acceptable": True,
                    "namespace_filename": namespace_filename,
                }
            )

            if reference_image:
                # I need a function to create generative images of different emotions: happiness, sadness, anger, surprise, fear, disgust, pondering
                # the function should take in the reference image and the emotion and return a base64_encoded_str
                # the function should be called for each emotion
                # the base64_encoded_str is passed into the extract_personality_from_image function

                # Use the reference image to create generative images of different emotions: happiness, sadness, anger, surprise, fear, disgust, pondering
                # namespace is (user_id, assistant_id, "identity")
                # key is the assistant_id
                # metadata contains "emotion" and "base64_encoded_str"
                # page_content is the description of the image
                # filename is the filename of the reference image with the emotion appended to the end with an underscore
                # the description is created with extract_personality_from_image
                # add "synthetic" True to the metadata
                # add "content_type": "image/jpeg" to the metadata
                # set as vectorstore_acceptable True, adapter_acceptable False, analysis_acceptable False
                # append to the list of documents
                # an api endpoint provides an endpoint to allow for the search of the store for metadata for "emotion", "content_type", and "synthetic" to display the images on load of the avatar once and caches all results then uses the results on emotion trigger.
                # The frontend searches the metadata for "emotion", "content_type", and "synthetic" to display the images

                from src.anubis.utils.media_generation.reference_image import (
                    store_reference_image,
                )

                doc_json = doc.to_json()
                # A portrait the deep-research acquisition found must never
                # replace one the creator chose: the two can be in flight at
                # the same moment, because the avatar-creation screen uploads
                # the creator's photo while the research job is already
                # running. The acquisition marks its entry, and that mark is
                # the only thing that makes this write conditional.
                bootstrap_reference = bool(metadata.get("bootstrap_reference", False))

                # What the reference depicts decides how its emotion media is
                # prompted: a person's stills change only the facial
                # expression, while a logo or an abstract interface has no
                # face to change and is colored and lit for each emotion
                # instead (asking for an expression there invents a person).
                # Classified once here, kept with the image for regeneration.
                # The same call predicts whether the video vendor's content
                # moderation would refuse the rendered result (a trademarked
                # character, a weapon, a fighting pose...), so that refusal
                # is caught before anything is rendered and charged.
                from src.anubis.utils.media_generation.reference_subject import (
                    assessment_store_fields,
                    classify_reference_subject,
                )

                reference_assessment = await classify_reference_subject(
                    full_uri, runtime.context
                )
                reference_subject = reference_assessment["subject"]
                _emit_media_progress(
                    "reference_subject",
                    subject=reference_subject,
                    reasoning=reference_assessment.get("reasoning", ""),
                    moderation_risk=reference_assessment.get("moderation_risk"),
                    moderation_reasons=reference_assessment.get("moderation_reasons"),
                )

                from src.anubis.utils.media_generation.portrait_candidates import (
                    store_portrait_candidate,
                )
                from src.anubis.utils.media_generation.reference_image import (
                    read_reference_image,
                    reference_image_lock,
                )

                reference_assessment_fields = assessment_store_fields(
                    reference_assessment
                )
                # Keep the uploaded portrait, with the analysis just paid for,
                # as a portrait candidate: switching away from this portrait
                # and back again later then costs no model call.
                try:
                    await store_portrait_candidate(
                        store,
                        user_id=user_id,
                        assistant_id=assistant_id,
                        namespace_filename=namespace_filename or "",
                        filename=filename,
                        image_data_uri=full_uri,
                        reference_document_json=doc_json,
                        assessment_fields=reference_assessment_fields,
                    )
                except Exception:  # noqa: BLE001 - the candidate is optional
                    logger.warning(
                        "Could not keep %s as a portrait candidate",
                        filename,
                        exc_info=True,
                    )

                # store_reference_image invalidates the process-wide store
                # cache load_consciousness reads through, so the new portrait
                # is picked up on the next message. The previous portrait is
                # read under the same lock, so the generated media parked
                # below is parked under the portrait actually replaced.
                async with reference_image_lock(user_id, assistant_id):
                    previous_reference = await read_reference_image(
                        store, user_id, assistant_id
                    )
                    portrait_was_written = await store_reference_image(
                        store,
                        user_id=user_id,
                        assistant_id=assistant_id,
                        image_data_uri=full_uri,
                        document_json=doc_json,
                        assessment_fields=reference_assessment_fields,
                        source_url=metadata.get("reference_source_url") or None,
                        replace=not bootstrap_reference,
                        lock_already_held=True,
                    )
                if not portrait_was_written:
                    # The creator's own portrait is already stored. Leave the
                    # creator's portrait and the emotion media generated from
                    # the creator's portrait exactly as stored.
                    _emit_media_progress(
                        "reference_image_skipped",
                        reason="This avatar already has a portrait; the researched one was discarded.",
                    )
                else:
                    # A new portrait parks the stills, idle loops and lip-sync
                    # clips of the previous face (never deletes them) and
                    # restores media parked earlier for the new face. New
                    # stills and loops wait for Create generative reference
                    # videos — uploading the reference must not spend at the
                    # vendor.
                    configurable = (config or {}).get("configurable") or {}
                    await _generate_emotion_media_after_reference_image(
                        runtime.context,
                        user_id,
                        assistant_id,
                        full_uri,
                        subject=reference_subject,
                        assessment=reference_assessment,
                        subscription_tier=configurable.get("subscription_tier"),
                        minimum_tier=configurable.get("emotion_media_minimum_tier"),
                        previous_reference_image_data_uri=str(
                            (previous_reference or {}).get("reference_image_data")
                            or ""
                        )
                        or None,
                    )
                doc.metadata.update(
                    {
                        "namespace": "reference_image",
                        "vectorstore_acceptable": False,
                        "adapter_acceptable": False,
                        "namespace_filename": namespace_filename,
                    }
                )
                return [doc]

            # Keep the image bytes so the owner can promote this upload to the
            # portrait later without uploading the image again. No model call:
            # the portrait analysis runs only if and when the owner chooses
            # this image.
            if _is_full_image_data_uri(full_uri) and namespace_filename:
                from src.anubis.utils.media_generation.portrait_candidates import (
                    store_portrait_candidate,
                )

                try:
                    await store_portrait_candidate(
                        store,
                        user_id=user_id,
                        assistant_id=assistant_id,
                        namespace_filename=namespace_filename,
                        filename=filename,
                        image_data_uri=full_uri,
                    )
                except Exception:  # noqa: BLE001 - the candidate is optional
                    logger.warning(
                        "Could not keep %s as a portrait candidate",
                        filename,
                        exc_info=True,
                    )

            description_text = (doc.page_content or "").strip()
            if not description_text:
                doc.metadata.update(
                    {"namespace": "identity", "vectorstore_acceptable": False}
                )
                return [doc]

            try:
                reference_classifier = ReferenceDocumentClassificationClass()
                reference_response = await reference_classifier.classify(
                    description_text[:CLASSIFICATION_INPUT_CHAR_LIMIT]
                )
                is_menu_or_religious_text = bool(
                    reference_response.get("is_menu_or_religious_text", False)
                )
                reference_reasoning = reference_response.get("reasoning", "")
            except Exception as e:
                logger.warning(
                    "Image description reference classification failed: %s", e
                )
                is_menu_or_religious_text = False
                reference_reasoning = ""

            target_namespace = "document" if is_menu_or_religious_text else "identity"
            classified_situation = (
                "proprietary_content" if is_menu_or_religious_text else "image_identity"
            )

            description_media_item = {
                "type": "text",
                "content": description_text,
                "metadata": {
                    "filename": filename,
                    "user_id": user_id,
                    "assistant_id": assistant_id,
                    "source": "image_description",
                    "image_filename": filename,
                },
            }
            classification_metadata = {
                "classified_situation": classified_situation,
                "reference_classification_reasoning": reference_reasoning,
                "is_menu_or_religious_text": is_menu_or_religious_text,
                "image_filename": filename,
            }

            documents = await process_text_media_item_target_for_vectorstore(
                media_item=description_media_item,
                user_id=user_id,
                assistant_id=assistant_id,
                classification_metadata=classification_metadata,
                use_semantic_chunks=False,
                namespace=target_namespace,
            )
            for d in documents:
                d.metadata.update(
                    {
                        "vectorstore_acceptable": True,
                        "adapter_acceptable": False,
                        "analysis_acceptable": True,
                        "namespace_filename": namespace_filename,
                    }
                )
            return documents

        elif media_type == "text":
            documents = await process_text_to_document(
                metadata=metadata,
                user_id=user_id,
                assistant_id=assistant_id,
                media_item=media_item,
                store=store,
                avatar_name=_assistant_name(config),
                avatar_description=_assistant_description(config),
            )
            return documents
        elif media_type == "log":
            # .log files bypass the content-situation classifier and are
            # token-aware chunked straight into the ``document`` namespace.
            classification_metadata = {
                "classified_situation": "log_file",
                "classification_reasoning": (
                    "log files bypass classification and are chunked directly"
                ),
                "is_menu_or_religious_text": False,
            }
            documents = await process_text_media_item_target_for_vectorstore(
                media_item=media_item,
                user_id=user_id,
                assistant_id=assistant_id,
                classification_metadata=classification_metadata,
                use_semantic_chunks=False,
                namespace="document",
            )
            for document in documents:
                document.metadata.update(
                    {
                        "vectorstore_acceptable": True,
                        "adapter_acceptable": False,
                        "analysis_acceptable": False,
                        "synthetic": False,
                        "namespace_filename": namespace_filename,
                    }
                )
            return documents
        elif (
            media_type == "json"
        ):  # formatted proprietary llm content (chatgpt, claude, grok, etc.)
            content = media_item.get("content")

            # CSV preprocessing in webapp.py emits ``{"statements": [...]}``
            # where each statement is the avatar-identity contract shape:
            # ``{"messages": [{"role": "assistant", "content": "..."}],
            #    "metadata": {"target": "...", "source": "..."}}``.
            # Treat these as quote-namespace Documents so they feed both
            # retrieval and adapter training, with per-statement target /
            # source metadata flowing to each Document.
            if isinstance(content, bytes):
                content = json.loads(content)

            if isinstance(content, dict) and isinstance(
                content.get("statements"), list
            ):
                final_documents: List[Document] = []
                base_metadata = dict(media_item.get("metadata") or {})
                for statement in content["statements"]:
                    if not isinstance(statement, dict):
                        continue
                    stmt_messages = statement.get("messages") or []
                    stmt_meta_raw = statement.get("metadata") or {}
                    statement_metadata = dict(base_metadata)
                    statement_metadata.update(
                        {k: v for k, v in stmt_meta_raw.items() if v is not None}
                    )
                    # The uploaded file's identity is authoritative: a per-line
                    # ``metadata`` block inside a .json/.jsonl statement must not be
                    # able to rename the document. Without this, a line carrying
                    # ``{"metadata": {"filename": ...}}`` (or "namespace_filename")
                    # silently overrode the upload name, so /list_avatar_documents
                    # and /delete_avatar_document would show and key a name the user
                    # never uploaded — breaking "the original filename must be
                    # persisted on upload". Re-assert the upload-derived identity
                    # fields after the merge; only descriptive fields (``source``,
                    # ``target``) below are still enriched from in-file metadata.
                    for upload_authoritative_key in (
                        "filename",
                        "namespace_filename",
                        "filename_uuid5",
                    ):
                        if upload_authoritative_key in base_metadata:
                            statement_metadata[upload_authoritative_key] = (
                                base_metadata[upload_authoritative_key]
                            )
                    target_name = (
                        stmt_meta_raw.get("target")
                        or statement_metadata.get("target")
                        or statement_metadata.get("target_name")
                    )
                    if target_name:
                        statement_metadata["target_name"] = target_name
                    source_label = (
                        stmt_meta_raw.get("source")
                        or statement_metadata.get("source")
                        or statement_metadata.get("filename")
                    )
                    if source_label:
                        statement_metadata["source"] = source_label

                    classification_metadata = {
                        "classified_situation": "tweets_or_quotes",
                        "classification_reasoning": (
                            "csv_preprocessed_avatar_identity_statements"
                        ),
                        "quotes_per_line": True,
                        "target_name": target_name,
                    }

                    for message in stmt_messages:
                        if not isinstance(message, dict):
                            continue
                        text = (message.get("content") or "").strip()
                        if not text:
                            continue
                        statement_media_item = {
                            "type": "json",
                            "content": text,
                            "metadata": statement_metadata,
                        }
                        documents = (
                            await process_text_media_item_target_for_vectorstore(
                                media_item=statement_media_item,
                                user_id=user_id,
                                assistant_id=assistant_id,
                                classification_metadata=classification_metadata,
                                use_semantic_chunks=False,
                                namespace="quote",
                            )
                        )
                        for document in documents:
                            document.metadata.update(
                                {
                                    "vectorstore_acceptable": True,
                                    "adapter_acceptable": True,
                                    "analysis_acceptable": True,
                                    "adapter_formatted": False,
                                    "synthetic": False,
                                    "namespace_filename": namespace_filename,
                                }
                            )
                            final_documents.append(document)

                        # FINAL DOCUMENTS ARE USED TO CALIBRATE THE GROUND_TRUTH_FEATURES
                # NOTE: the direct-quote cloud is NOT recalibrated here any more.
                # See the matching note in helper_functions.process_text_to_document:
                # ``_calibrate_ground_truth_after_batch`` (src/api/media_jobs.py)
                # runs exactly one fit per upload batch, after indexing.

                return final_documents

            # Existing single-conversation shape: ``{"messages": [...]}``. Any
            # other shape is unrecognized — return a clear error Document
            # instead of raising KeyError so one malformed JSON file cannot
            # crash the batch (tabular JSON is converted to statements at the
            # API edge before this handler ever sees the file).
            messages = content.get("messages") if isinstance(content, dict) else None
            if not isinstance(messages, list):
                logger.warning(
                    "Unrecognized JSON shape in %s: expected a dict with a "
                    "'statements' or 'messages' list",
                    filename,
                )
                return [
                    Document(
                        page_content=(
                            "[Unrecognized JSON shape: expected an object with a "
                            "'statements' or 'messages' list]"
                        ),
                        metadata={
                            "status": "error",
                            "error": (
                                "unrecognized_json_shape: expected 'statements' "
                                "or 'messages'"
                            ),
                            "filename": filename,
                        },
                    )
                ]
            classification_metadata = {
                "classified_situation": "conversation_facts",
                "classification_reasoning": "user_selected_classification_of_ai_human_conversation",
            }
            final_documents = []
            for message in messages:
                message_content = (
                    message.get("content") if isinstance(message, dict) else None
                )
                if not message_content:
                    logger.warning(
                        "Skipping malformed message entry (no content) in %s",
                        filename,
                    )
                    continue
                media_item["content"] = message_content
                documents = await process_text_media_item_target_for_vectorstore(
                    media_item=media_item,
                    user_id=user_id,
                    assistant_id=assistant_id,
                    classification_metadata=classification_metadata,
                    use_semantic_chunks=False,
                )

                for document in documents:
                    document.metadata.update(
                        {
                            "vectorstore_acceptable": True,
                            "namespace_filename": namespace_filename,
                        }
                    )
                    final_documents.append(document)

            return final_documents
        # NOTE: ``type == "url"`` is handled before the leaf semaphore guard by
        # _expand_url_media_item (see the early return at the top of this
        # function) so it never reaches this branch chain.

        elif media_type == "pdf":
            """Extract text from each PDF page and route it through process_text_to_document
            so reference + content situation classifiers decide the namespace per page."""
            pdf_bytes = media_item.get("bytes")
            if not pdf_bytes:
                pdf_uri = _full_data_uri_from_media_dict(media_item)
                if pdf_uri:
                    pdf_bytes = _decode_data_uri_base64_payload(pdf_uri)
            if not pdf_bytes:
                return [
                    Document(
                        page_content="[PDF bytes missing]",
                        metadata={
                            "status": "error",
                            "error": "missing_pdf_bytes",
                            "filename": filename,
                        },
                    )
                ]
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp_file:
                tmp_file.write(pdf_bytes)
                tmp_path = tmp_file.name
            try:
                loader = PyPDFLoader(tmp_path)
                # PyPDFLoader.load() is synchronous and pypdf parsing is
                # CPU-bound; offload so the event loop isn't blocked.
                pages = await asyncio.to_thread(loader.load)
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

            final_documents: List[Document] = []
            for page_idx, page_doc in enumerate(pages):
                page_text = (page_doc.page_content or "").strip()
                if not page_text:
                    continue
                page_media_item = {
                    "type": "text",
                    "content": page_text,
                    "metadata": {
                        "filename": filename,
                        "user_id": user_id,
                        "assistant_id": assistant_id,
                        "source": "pdf_page",
                        "pdf_page_index": page_idx,
                        "namespace_filename": namespace_filename,
                        "reference_media": bool(metadata.get("reference_media")),
                    },
                }
                documents = await process_text_to_document(
                    metadata=page_media_item["metadata"],
                    user_id=user_id,
                    assistant_id=assistant_id,
                    media_item=page_media_item,
                    store=store,
                )
                for d in documents:
                    d.metadata.setdefault("pdf_page_index", page_idx)
                    d.metadata["namespace_filename"] = namespace_filename
                final_documents.extend(documents)

            return final_documents

        elif media_type in ("audio", "video"):
            """Diarize audio (or audio extracted from video) using the hosted
            ``transcribe_audio_diarize`` helper and route the structured
            transcript through ``process_dialogue_json_to_documents``.

            Reference audio is a special case: we never run the diarizer on
            it (the goal is to anchor a known speaker for *future* uploads).
            We persist the reference audio URI under ``(user_id, assistant_id,
            "reference_audio")`` so the next non-reference upload can use it.
            """
            from src.anubis.utils.voice.reference_eligibility import (
                reference_clip_rejection,
                reference_source_rejection,
            )

            reference_audio = metadata.get("reference_audio", False)
            # Batch-wide "no single target": every detected speaker is the avatar.
            # Diarization still runs, but no stored reference clip is required and
            # known-speaker labelling is skipped (every turn is forced is_target).
            create_reference_media_from_playlist = bool(
                metadata.get("create_reference_media_from_playlist", False)
            )
            # The server decides the reference: the first audio or video upload
            # that is a single recording, and that yields a clip the diarizer can
            # use, becomes the reference clip. Later uploads keep a usable stored
            # reference and are processed as ordinary speech. A stored clip that
            # cannot anchor the diarizer counts as no reference at all, so the
            # next upload that does yield a usable clip takes the stored clip's
            # place rather than leaving the avatar anchored to nothing.
            promoted_to_reference = False
            if (
                not reference_audio
                and not create_reference_media_from_playlist
                and not metadata.get("reference_media")
            ):
                stored_reference, _stored_reference_problem = (
                    await read_usable_reference_audio(
                        store, user_id, assistant_id, context=runtime.context
                    )
                )
                if stored_reference is None:
                    promotion_rejection = reference_source_rejection(
                        filename=filename,
                        url_kind=metadata.get("url_kind"),
                        media_type=media_type,
                    )
                    if promotion_rejection is not None:
                        logger.info(
                            "Not promoting %s to the reference clip for %s: %s",
                            filename,
                            assistant_id,
                            promotion_rejection,
                        )
                        _emit_media_progress(
                            "reference_audio_skipped",
                            filename=filename,
                            reason=promotion_rejection,
                        )
                    else:
                        reference_audio = True
                        promoted_to_reference = True
                        logger.info(
                            "No usable reference audio for %s; promoting %s to the reference clip",
                            assistant_id,
                            filename,
                        )

            payload_uri = _full_data_uri_from_media_dict(media_item)
            audio_url = ""
            if isinstance(media_item.get("audio_url"), dict):
                audio_url = (media_item.get("audio_url") or {}).get("url", "").strip()
            video_url = ""
            if isinstance(media_item.get("video_url"), dict):
                video_url = (media_item.get("video_url") or {}).get("url", "").strip()
            content_type = metadata.get("content_type")

            if not payload_uri and not audio_url and not video_url:
                return [
                    Document(
                        page_content=f"[{media_type.capitalize()} missing payload and URL]",
                        metadata={
                            "status": "error",
                            "error": f"missing_{media_type}_payload",
                            "filename": filename,
                        },
                    )
                ]

            if bool(metadata.get("reference_media")):
                # ``extract_video_audio_b64`` and ``transcribe_audio`` are the
                # module-level imports. Importing either name again inside this
                # function makes the name local to the whole function, and the
                # fallback transcription at the end of the audio branch then
                # fails with UnboundLocalError.
                from src.subgraphs.process_media_graph.utils.helper_functions import (
                    store_explicit_reference_media_documents,
                )

                audio_for_transcript = payload_uri
                if media_type == "video" and payload_uri:
                    extracted_audio_uri, _extracted_name = extract_video_audio_b64(
                        payload_uri, filename=filename
                    )
                    audio_for_transcript = extracted_audio_uri
                try:
                    plain = await transcribe_audio(
                        audio_base64=audio_for_transcript,
                        context=runtime.context,
                        filename=filename,
                    )
                    await record_speech_api_usage(plain, config, user_id, assistant_id)
                    plain_text = (plain.get("text") or "").strip()
                except Exception as transcription_error:
                    logger.exception(
                        "reference_media transcription failed for %s: %s",
                        filename,
                        transcription_error,
                    )
                    return [
                        Document(
                            page_content=(
                                f"[{media_type.capitalize()} transcription failed: "
                                f"{transcription_error}]"
                            ),
                            metadata={
                                "status": "error",
                                "error": f"transcription_failed: {transcription_error}",
                                "filename": filename,
                                "namespace_filename": namespace_filename,
                            },
                        )
                    ]
                if not plain_text:
                    return [
                        Document(
                            page_content="[Reference media produced no transcript]",
                            metadata={
                                "status": "error",
                                "error": "empty_reference_media_transcript",
                                "filename": filename,
                                "namespace_filename": namespace_filename,
                            },
                        )
                    ]
                return await store_explicit_reference_media_documents(
                    media_item={
                        "type": "text",
                        "content": plain_text,
                        "metadata": {
                            "filename": filename,
                            "user_id": user_id,
                            "assistant_id": assistant_id,
                            "source": f"reference_media_{media_type}",
                            "namespace_filename": namespace_filename,
                            "reference_media": True,
                        },
                    },
                    user_id=user_id,
                    assistant_id=assistant_id,
                    namespace_filename=namespace_filename,
                )

            if (
                media_type == "audio"
                and reference_audio
                and not promoted_to_reference
                and payload_uri
                and not _is_full_audio_data_uri(payload_uri)
            ):
                return [
                    Document(
                        page_content=(
                            "[Reference audio requires media_item.base64_encoded_str "
                            "as the full data:audio/...;base64,... string from upstream]"
                        ),
                        metadata={
                            "status": "error",
                            "error": "invalid_reference_audio_data_uri",
                            "filename": filename,
                            "namespace_filename": namespace_filename,
                        },
                    )
                ]

            # Accumulates every document produced for this upload. For a
            # reference upload it first holds the stored reference document,
            # then the body below extends it with the documents produced by
            # diarizing the original payload_uri. For a normal upload it starts
            # empty and the body extends it before the final return.
            all_documents: List[Document] = []

            # ---------------------------------------------------------------
            # Reference-audio: persist for known-speaker labelling on later
            # uploads. Do not diarize the reference itself. Will be the same text spoken for most people.
            # ---------------------------------------------------------------
            voice_clip_collected_for_item = False
            reference_written = False
            # The single diarizer response of a promoted reference upload, the
            # speaker labels the reference identity check assigned to the
            # avatar (``None`` keeps the dominant-speaker rule), and whether
            # that single diarizer call failed.
            promoted_upload_diarization: Optional[Dict[str, Any]] = None
            promoted_avatar_speaker_labels: Optional[List[str]] = None
            promoted_upload_diarization_failed = False

            # A source that publishes a speaker-labelled transcript of this
            # exact video has already named every speaker, so no audio is sent
            # to a diarizer. ``published_diarization`` holds the published
            # transcript with the speakers' published names;
            # ``published_avatar_speaker_names`` holds the published names that
            # are the avatar's name.
            published_diarization: Optional[Dict[str, Any]] = None
            published_avatar_speaker_names: List[str] = []
            if (
                str(
                    getattr(runtime.context, "published_transcript_lookup_enabled", None)
                    or "TRUE"
                ).upper()
                == "TRUE"
                and _assistant_name(config)
                and not create_reference_media_from_playlist
            ):
                from src.anubis.utils.speech.published_transcripts import (
                    load_published_transcript_as_diarization,
                    speaker_name_matches_avatar,
                )

                published_diarization = await load_published_transcript_as_diarization(
                    metadata.get("source") or filename
                )
                if published_diarization is not None:
                    published_avatar_speaker_names = sorted(
                        {
                            str(segment["speaker"])
                            for segment in published_diarization["segments"]
                            if speaker_name_matches_avatar(
                                str(segment["speaker"]), _assistant_name(config)
                            )
                        }
                    )
                    _emit_media_progress(
                        "published_transcript_used",
                        filename=filename,
                        transcript_url=published_diarization.get(
                            "published_transcript_url"
                        ),
                        segments=len(published_diarization["segments"]),
                        avatar_is_a_speaker=bool(published_avatar_speaker_names),
                    )
            if (media_type == "audio" or media_type == "video") and reference_audio:
                # Reference clip pipeline: extract a single-speaker, speech-bearing
                # mp3 (the dominant speaker by total speech time across diarized,
                # text-bearing segments), then run the existing ``transcribe_audio``
                # heuristics (denoise + highest-RMS N-second window) over that
                # target-only track. Video first extracts the audio track so both
                # branches share the same code path.
                if media_type == "video":
                    audio_uri, audio_name = await asyncio.to_thread(
                        extract_video_audio_b64, payload_uri, filename
                    )
                else:
                    audio_uri = payload_uri
                    audio_name = filename

                # Concurrent items of one batch take the avatar's lock so exactly
                # one of them writes the reference; the others see the stored
                # clip and continue as ordinary speech.
                # A source that names a body of work rather than one recording
                # can never anchor the diarizer, however the item was flagged.
                source_rejection = reference_source_rejection(
                    filename=filename,
                    url_kind=metadata.get("url_kind"),
                    media_type=media_type,
                )
                async with reference_audio_lock(user_id, assistant_id):
                    existing_reference, _existing_problem = (
                        await read_usable_reference_audio(
                            store, user_id, assistant_id, context=runtime.context
                        )
                    )
                    if existing_reference is not None:
                        logger.info(
                            "Reference audio for %s already stored (%s); processing %s as ordinary speech",
                            assistant_id,
                            existing_reference.get("filename"),
                            filename,
                        )
                    elif source_rejection is not None:
                        logger.info(
                            "Not storing a reference clip from %s for %s: %s",
                            filename,
                            assistant_id,
                            source_rejection,
                        )
                        _emit_media_progress(
                            "reference_audio_skipped",
                            filename=filename,
                            reason=source_rejection,
                        )
                    else:
                        # Diarize once. The one response below is reused for the
                        # reference clip, the voice-clone track and the dialogue
                        # documents; before 2026-11-17 the same audio was sent
                        # to the diarizer three times and two of the three calls
                        # were never recorded.
                        try:
                            if published_diarization is not None:
                                # The published transcript stands in for the
                                # diarizer call; nothing is paid or recorded.
                                promoted_upload_diarization = published_diarization
                            else:
                                promoted_upload_diarization = await _diarize_promoted_reference_upload(
                                    audio_uri,
                                    audio_name,
                                    runtime.context,
                                    config,
                                    user_id,
                                    assistant_id,
                                )
                        except Exception as promoted_diarization_error:
                            logger.exception(
                                "Diarizing the promoted reference upload %s failed: %s",
                                filename,
                                promoted_diarization_error,
                            )
                            promoted_upload_diarization = None
                            promoted_upload_diarization_failed = True

                        # Reference identity check. A published transcript
                        # names the avatar outright. Otherwise a text-only call
                        # over the transcript already paid for decides which
                        # speaker labels are the avatar, so an interviewer who
                        # talks more than the avatar is never stored as the
                        # anchor.
                        avatar_absent_from_recording = False
                        if published_diarization is not None:
                            if published_avatar_speaker_names:
                                promoted_avatar_speaker_labels = list(
                                    published_avatar_speaker_names
                                )
                            else:
                                avatar_absent_from_recording = True
                        elif promoted_upload_diarization is not None:
                            from src.subgraphs.process_media_graph.utils.target_attribution import (
                                identify_avatar_speaker_labels,
                            )

                            identification = await identify_avatar_speaker_labels(
                                coalesce_segments_by_speaker(
                                    promoted_upload_diarization.get("segments") or []
                                ),
                                avatar_name=_assistant_name(config),
                            )
                            if identification is not None:
                                _emit_media_progress(
                                    "reference_identity_check",
                                    filename=filename,
                                    verdict=identification.verdict,
                                    confidence=identification.confidence,
                                    avatar_speaker_labels=identification.avatar_speaker_labels,
                                )
                                if identification.verdict == "identified":
                                    promoted_avatar_speaker_labels = list(
                                        identification.avatar_speaker_labels
                                    )
                                elif identification.verdict == "absent":
                                    avatar_absent_from_recording = True

                        if promoted_upload_diarization is None:
                            transcription_dict = {}
                        elif avatar_absent_from_recording:
                            transcription_dict = {}
                            logger.info(
                                "No reference clip stored from %s for %s: the "
                                "transcript shows that %s is not a speaker",
                                filename,
                                assistant_id,
                                _assistant_name(config),
                            )
                        else:
                            transcription_dict = await isolate_dominant_speaker_audio_b64(
                                audio_uri,
                                context=runtime.context,
                                filename=audio_name,
                                content_type="audio/mp3",
                                reference_audio=True,
                                diarization=promoted_upload_diarization,
                                target_speaker_labels=promoted_avatar_speaker_labels,
                            )
                        # The helper returns a coherent triple: the encoded mp3 of
                        # the dominant speaker's clip, its duration, and the
                        # transcript ``text`` that matches that clip.
                        ref_payload_uri = transcription_dict.get(
                            "audio_base64_preprocessed", ""
                        )
                        transcription_text = transcription_dict.get("text") or ""
                        ref_duration = transcription_dict.get("duration")
                        # When no single speaker stood out, the helper hands back
                        # the whole original audio with no duration and no
                        # transcript. Storing that fallback would anchor the
                        # avatar to a clip the diarizer rejects outright, and
                        # nothing but an explicit owner action could undo the
                        # write, so the upload is processed as ordinary speech
                        # and the next upload gets the chance instead.
                        clip_rejection = reference_clip_rejection(
                            audio_data_uri=ref_payload_uri,
                            transcript_text=transcription_text,
                            duration_seconds=ref_duration,
                            maximum_seconds=getattr(
                                runtime.context, "reference_audio_clip_max_seconds", None
                            ),
                            minimum_seconds=getattr(
                                runtime.context, "reference_audio_minimum_seconds", None
                            ),
                        )
                        if avatar_absent_from_recording:
                            clip_rejection = "avatar_not_a_speaker_in_recording"
                        if clip_rejection is not None:
                            logger.info(
                                "No reference clip stored from %s for %s: %s",
                                filename,
                                assistant_id,
                                clip_rejection,
                            )
                            _emit_media_progress(
                                "reference_audio_skipped",
                                filename=filename,
                                reason=clip_rejection,
                            )
                        else:
                            reference_document = await store_reference_audio(
                                store,
                                user_id=user_id,
                                assistant_id=assistant_id,
                                audio_data_uri=ref_payload_uri,
                                transcript_text=transcription_text,
                                filename=filename,
                                namespace_filename=namespace_filename,
                                duration_seconds=ref_duration,
                                source="upload",
                                replace=False,
                                lock_already_held=True,
                            )
                            if reference_document is not None:
                                all_documents.append(reference_document)
                                reference_written = True

                if reference_written:
                    # The reference recording is also voice-clone material. The
                    # ≤9.5 s clip above anchors the diarizer; the clone wants
                    # every second of the avatar speaking, so the same isolation
                    # runs once more without the reference cap and the whole
                    # target-only track is added to the corpus.
                    isolated_voice_seconds = await _collect_voice_clip_from_isolated_audio(
                        runtime.context,
                        config,
                        user_id=user_id,
                        assistant_id=assistant_id,
                        audio_uri=audio_uri,
                        filename=audio_name,
                        source_document_name=filename,
                        diarization=promoted_upload_diarization,
                        target_speaker_labels=promoted_avatar_speaker_labels,
                    )
                    # Only a clip that was actually stored replaces the
                    # target-turn cut below; an isolation that stored nothing
                    # leaves the cut as the fallback.
                    voice_clip_collected_for_item = isolated_voice_seconds > 0

                    # Compare the reference transcript to the calibration
                    # sentence. Run the synchronous SentenceTransformer load +
                    # encode + similarity off the event loop: the work is
                    # CPU/GPU-bound and would otherwise freeze the single asyncio
                    # loop, starving the media-job SSE stream and any concurrent
                    # request (e.g. the progress endpoint's auth call).
                    # The shared sentence embedder is used, not a model loaded
                    # for each upload: a model load changes the torch default
                    # dtype for the whole process while the load runs (see
                    # model_load_guard) and costs seconds on every upload.
                    def _compute_reference_similarity() -> Any:
                        from src.anubis.utils.runtime_handles import (
                            run_with_sentence_embedder,
                        )

                        reference_audio_sentence = (
                            "The quick fox jumped over the brown lazy dog."
                        )

                        def _similarity_to_calibration_sentence(model: Any) -> Any:
                            embedding = model.encode(transcription_text)
                            reference_audio_embedding = model.encode(
                                reference_audio_sentence
                            )
                            return model.similarity(
                                embedding, reference_audio_embedding
                            )

                        return run_with_sentence_embedder(
                            _similarity_to_calibration_sentence
                        )

                    similarity = await asyncio.to_thread(_compute_reference_similarity)
                    if similarity >= 0.80:
                        # The reference upload IS the calibration sentence, so
                        # the recording carries no real content beyond the voice
                        # sample. The reference clip is stored; return just the
                        # reference document.
                        logger.info(
                            "Reference audio matches calibration sentence (similarity=%s); skipping content processing",
                            similarity,
                        )
                        return all_documents

                    # Dissimilar -> the upload carries real content. Treat the
                    # original audio as a normal (non-reference) upload from here
                    # on: the diarization body below pulls the reference clip
                    # just stored (for known-speaker labelling), diarizes the full
                    # payload_uri, identifies speakers, and routes dialogue /
                    # monologue / biographical facts exactly like any other audio
                    # document. The body extends ``all_documents`` (already
                    # holding the reference document) and returns the list.
                    logger.info(
                        "Reference audio dissimilar to calibration sentence (similarity=%s); diarizing original payload as a non-reference upload",
                        similarity,
                    )
                reference_audio = False

            # ---------------------------------------------------------------
            # Pull the stored reference audio (if any) so the diarizer can
            # label the target speaker via known_speaker_references.
            # ---------------------------------------------------------------
            encoded_reference_audio = None
            # The reference clip's own transcription text, used by the target
            # attribution pass as content evidence for which speaker labels
            # belong to the target. Read from the stored reference Document
            # (LangChain serialization nests page_content under kwargs).
            reference_transcript_text = ""
            if (
                not create_reference_media_from_playlist
            ):  # Every entity is the target during create_reference_media_from_playlist
                # Only a usable clip is handed to the diarizer. Sending a clip
                # outside the duration the diarizer accepts makes the whole call
                # fail, and the failure path treats every speaker in the
                # recording as the avatar; running unlabelled is the safer of
                # the two outcomes.
                stored_reference, _anchor_problem = await read_usable_reference_audio(
                    store, user_id, assistant_id, context=runtime.context
                )
                if stored_reference is not None:
                    encoded_reference_audio = (
                        stored_reference.get("audio_data_uri") or None
                    )
                    reference_transcript_text = (
                        stored_reference.get("transcript_text") or ""
                    )

            if not payload_uri:
                # URL-only path - the upload pipeline currently base64-encodes
                # bytes for the file path before reaching here, so this is
                # only hit when a URL was passed without bytes. The
                # URLDocumentLoaderClass.load() YouTube path already returns a
                # base64 payload in payload_uri.
                logger.info(
                    "%s %s has only a URL and no inline bytes; diarization skipped",
                    media_type,
                    filename,
                )
                all_documents.append(
                    Document(
                        page_content=f"[{media_type.capitalize()} URL pointer: {audio_url or video_url}]",
                        metadata={
                            "user_id": user_id,
                            "assistant_id": assistant_id,
                            "created_at": datetime.now(tz=timezone.utc).isoformat(),
                            "type": media_type,
                            "filename": filename,
                            "vectorstore_acceptable": False,
                            "status": "url_only_no_bytes",
                        },
                    )
                )
                return all_documents
            # Whether the diarizer call itself failed, as opposed to running
            # and finding one speaker. The fallback path below reads this to
            # decide whether "this is the avatar" may be presumed at all.
            diarization_failed = False
            try:
                if published_diarization is not None:
                    # The published transcript names every speaker. The
                    # avatar's turns take the known-speaker label; every other
                    # speaker keeps the published name.
                    diar_response = _relabel_reference_speaker_segments(
                        published_diarization,
                        reference_written=True,
                        avatar_speaker_labels=published_avatar_speaker_names
                        or ["<no published speaker is the avatar>"],
                        known_speaker_label=(
                            runtime.context.audio_diarization_known_speaker_name
                            or "avatar"
                        ),
                    )
                elif promoted_upload_diarization is not None:
                    # The promoted reference upload was already diarized above
                    # and that call was already recorded. Reuse the response:
                    # the segments the reference clip was cut from are the
                    # avatar's, so those segments take the known-speaker label
                    # that a diarizer call with the reference would have given.
                    diar_response = _relabel_reference_speaker_segments(
                        promoted_upload_diarization,
                        reference_written=reference_written,
                        avatar_speaker_labels=promoted_avatar_speaker_labels,
                        known_speaker_label=(
                            runtime.context.audio_diarization_known_speaker_name
                            or "avatar"
                        ),
                    )
                elif promoted_upload_diarization_failed:
                    raise RuntimeError(
                        "the single diarization call of the promoted reference "
                        "upload failed"
                    )
                else:
                    diar_response = await transcribe_audio_diarize(
                        media_base64=payload_uri,
                        context=runtime.context,
                        encoded_reference_audio=encoded_reference_audio,
                        filename=filename,
                        content_type=content_type,
                    )
                    await record_speech_api_usage(
                        diar_response, config, user_id, assistant_id
                    )
            except Exception as e:
                logger.exception(
                    "transcribe_audio_diarize failed for %s: %s; falling back to plain transcribe",
                    filename,
                    e,
                )
                diar_response = None
                # A failed call resolved nobody. The fallback below must not
                # then claim every speaker in the recording as the avatar.
                diarization_failed = True

            if diar_response:
                # DEV-only: persist the full diarized transcript (labeled speakers)
                # to disk for inspection. Placed here so it captures every routing
                # branch below, all of which consume this same diar_response.
                _write_dev_diarization_transcript(
                    diar_response,
                    source=(
                        metadata.get("source")
                        or filename
                        or f"{media_type}_transcription"
                    ),
                    filename=filename,
                    assistant_id=assistant_id,
                    runtime=runtime,
                )

            target_speaker_label = (
                runtime.context.audio_diarization_known_speaker_name or "avatar"
            )
            # ``target_speaker_label`` is the diarizer's label for the avatar's
            # turns and is not a person's name. Everything that needs the
            # person's name (fact extraction, scene summaries, document
            # metadata) receives the avatar's real name, so the label "avatar"
            # never reaches a stored fact as though "avatar" were a name.
            avatar_target_name = _assistant_name(config) or target_speaker_label

            # ---------------------------------------------------------------
            # create_reference_media_from_playlist: no single target speaker, so EVERY detected
            # speaker is the avatar. Routed only through standalone helpers / the
            # normal text classifier so the established dialogue path is never
            # touched. This branch returns early.
            #
            #   * MULTIPLE speakers -> one adapter-eligible ``quote`` Document per
            #     statement, each reusing the PRECEDING statement as its genuine
            #     question (``adapter_prompt``); the first statement has no
            #     predecessor so a question is synthesized for it downstream.
            #   * a SINGLE speaker -> a monologue: classified normally (monologue
            #     / tweets_or_quotes) via process_text_to_document, which already
            #     stores it in the vectorstore, marks it analysis-acceptable, and
            #     makes it adapter-acceptable with a synthesized prompt.
            # ---------------------------------------------------------------
            if create_reference_media_from_playlist:
                statements: List[Dict[str, Any]] = []
                for seg in (diar_response or {}).get("segments") or []:
                    if not isinstance(seg, dict):
                        continue
                    seg_text = (seg.get("text") or "").strip()
                    if not seg_text:
                        continue
                    statements.append(
                        {
                            "speaker": str(seg.get("speaker") or "unknown"),
                            "text": seg_text,
                            "start": seg.get("start"),
                            "end": seg.get("end"),
                            "is_target": True,
                        }
                    )

                if not statements:
                    # Diarization yielded no usable segments — fall back to a
                    # plain transcription pass and treat it as one statement.
                    try:
                        plain = await transcribe_audio(
                            audio_base64=payload_uri,
                            context=runtime.context,
                            filename=filename,
                        )
                        await record_speech_api_usage(
                            plain, config, user_id, assistant_id
                        )
                        plain_text = (plain.get("text") or "").strip()
                    except Exception as e:
                        logger.exception(
                            "create_reference_media_from_playlist transcription failed for %s: %s",
                            filename,
                            e,
                        )
                        all_documents.append(
                            Document(
                                page_content=f"[{media_type.capitalize()} transcription failed: {e}]",
                                metadata={
                                    "user_id": user_id,
                                    "assistant_id": assistant_id,
                                    "created_at": datetime.now(
                                        tz=timezone.utc
                                    ).isoformat(),
                                    "type": media_type,
                                    "filename": filename,
                                    "vectorstore_acceptable": False,
                                    "status": "error",
                                    "error": f"transcription_failed: {e}",
                                    "namespace_filename": namespace_filename,
                                },
                            )
                        )
                        return all_documents
                    if plain_text:
                        statements = [
                            {
                                "speaker": "unknown",
                                "text": plain_text,
                                "start": None,
                                "end": None,
                                "is_target": True,
                            }
                        ]

                if not statements:
                    all_documents.append(
                        Document(
                            page_content=f"[{media_type.capitalize()} transcription unavailable]",
                            metadata={
                                "user_id": user_id,
                                "assistant_id": assistant_id,
                                "created_at": datetime.now(tz=timezone.utc).isoformat(),
                                "type": media_type,
                                "filename": filename,
                                "vectorstore_acceptable": False,
                                "status": "transcription_unavailable",
                                "namespace_filename": namespace_filename,
                            },
                        )
                    )
                    return all_documents

                source_label = (
                    metadata.get("source") or filename or f"{media_type}_transcription"
                )
                multi_speaker = len({s["speaker"] for s in statements}) > 1

                if multi_speaker:
                    # Speaker-coalesce into alternating turns so each turn's
                    # predecessor is a clean, genuine question, then build one
                    # quote Q&A Document per statement (each reusing the preceding
                    # statement as its question; the first is synthesized
                    # downstream). No monologue is created for multi-speaker
                    # content — a monologue is the single-speaker case below.
                    turns = coalesce_segments_by_speaker(
                        merge_interleaved_fragments(statements)
                    )
                    quote_media_item = {
                        "metadata": {"filename": filename, "source": source_label}
                    }
                    quote_documents = build_all_speakers_quote_documents(
                        turns,
                        user_id=user_id,
                        assistant_id=assistant_id,
                        media_item=quote_media_item,
                        target_name=avatar_target_name,
                        multi_speaker=True,
                    )
                    for d in quote_documents:
                        d.metadata.setdefault("audio_filename", filename)
                        d.metadata["namespace_filename"] = namespace_filename
                    all_documents.extend(quote_documents)
                    return all_documents

                # Single speaker -> a monologue: classify normally (monologue /
                # tweets_or_quotes) over the full transcript, exactly like any
                # other single-speaker target text. That path already stores the
                # content in the vectorstore, marks it analysis-acceptable, and
                # makes it adapter-acceptable (a synthetic prompt is generated
                # downstream) — no custom handling needed here.
                full_text = "\n".join(
                    (s.get("text") or "").strip()
                    for s in statements
                    if (s.get("text") or "").strip()
                ).strip()
                single_media_item = {
                    "type": "text",
                    "content": full_text,
                    "metadata": {
                        "filename": filename,
                        "user_id": user_id,
                        "assistant_id": assistant_id,
                        "source": source_label,
                        "namespace_filename": namespace_filename,
                    },
                }
                documents = await process_text_to_document(
                    metadata=single_media_item["metadata"],
                    user_id=user_id,
                    assistant_id=assistant_id,
                    media_item=single_media_item,
                    store=store,
                )
                for d in documents:
                    d.metadata.setdefault("audio_filename", filename)
                    d.metadata["namespace_filename"] = namespace_filename
                all_documents.extend(documents)
                return all_documents

            # ---------------------------------------------------------------
            # Normalize diarizer segments, then coalesce consecutive
            # same-speaker segments into alternating turns. The number of
            # DISTINCT speaker labels decides the routing:
            #   * >1 speaker  -> full dialogue processing (quote turns +
            #     role-converted adapter conversation + biographical facts
            #     about the target from non-target turns).
            #   * 1 speaker   -> gate on is_target. The target's own speech is
            #     classified (monologue/tweets) into the quote namespace via
            #     process_text_to_document; a non-target lone speaker only ever
            #     yields biographical facts about the target (and nothing when
            #     they say nothing about the target).
            #   * 0 usable    -> transcribe once and apply the same is_target
            #     (reference-upload) gate.
            # ---------------------------------------------------------------
            segments_raw = (diar_response or {}).get("segments") or []
            normalized_segments: List[Dict[str, Any]] = []
            for seg in segments_raw:
                if not isinstance(seg, dict):
                    continue
                seg_text = (seg.get("text") or "").strip()
                if not seg_text:
                    continue
                speaker_label = seg.get("speaker") or "unknown"
                is_target = (
                    (
                        encoded_reference_audio is not None
                        or published_diarization is not None
                    )
                    and target_speaker_label is not None
                    and target_speaker_label.lower() in str(speaker_label).lower()
                )
                normalized_segments.append(
                    {
                        "speaker": str(speaker_label),
                        "text": seg_text,
                        "start": seg.get("start"),
                        "end": seg.get("end"),
                        "is_target": bool(is_target) or bool(reference_audio),
                        # Per-chunk diarization: the chunk this segment came
                        # from. Single-request (unchunked) diarization omits the
                        # field, so default to 0.
                        "chunk_idx": int(seg.get("chunk_idx") or 0),
                    }
                )

            # Overlapping speech arrives as alternating sub-second pieces of two
            # sentences; regroup the pieces per speaker before the turns are
            # built so one sentence is one turn instead of several one-word
            # quote documents.
            normalized_segments = merge_interleaved_fragments(
                normalized_segments,
                fragment_maximum_seconds=float(
                    getattr(
                        runtime.context,
                        "diarization_fragment_maximum_seconds",
                        None,
                    )
                    or 1.0
                ),
            )
            turns = coalesce_segments_by_speaker(normalized_segments)
            distinct_speakers = {t["speaker"] for t in turns}

            # ---------------------------------------------------------------
            # Target attribution. The diarizer only stamps the known-speaker
            # label on segments it confidently voice-matched to the short
            # reference clip, and per-chunk labels namespace the rest, so many
            # of the target's own turns arrive under generic per-chunk labels.
            # One structured-output pass reads the whole labeled transcript and
            # decides which labels belong to the target; the result is applied
            # as a UNION with the diarizer's votes (a label is only ever
            # promoted to the target, never demoted), then the turns are
            # re-coalesced so the target's speech merges under one label.
            # ---------------------------------------------------------------
            enable_target_speaker_attribution = (
                str(
                    getattr(
                        runtime.context,
                        "enable_target_speaker_attribution",
                        "TRUE",
                    )
                    or "TRUE"
                ).upper()
                == "TRUE"
            )
            if (
                enable_target_speaker_attribution
                and encoded_reference_audio is not None
                # A published transcript already names every speaker.
                and published_diarization is None
                and len(distinct_speakers) > 1
            ):
                try:
                    from src.subgraphs.process_media_graph.utils.target_attribution import (
                        adjudicate_target_speaker_labels,
                    )

                    attribution_map = await adjudicate_target_speaker_labels(
                        turns,
                        reference_transcript_text=reference_transcript_text,
                        target_name=avatar_target_name,
                        target_speaker_label=target_speaker_label,
                        context=runtime.context,
                    )
                except Exception as attribution_error:  # noqa: BLE001
                    attribution_map = None
                    logger.warning(
                        "target attribution raised (%s); keeping diarizer votes",
                        attribution_error,
                    )

                if attribution_map is None:
                    _emit_media_progress("target_attribution_failed", filename=filename)
                else:
                    promoted_labels = [
                        label for label, belongs in attribution_map.items() if belongs
                    ]
                    for turn in turns:
                        if attribution_map.get(turn["speaker"]):
                            turn["is_target"] = True
                            turn["speaker"] = target_speaker_label
                    # Re-coalesce so the newly unified target turns merge into
                    # the golden-format long turns; recompute the speaker set.
                    turns = coalesce_segments_by_speaker(turns)
                    distinct_speakers = {t["speaker"] for t in turns}
                    _emit_media_progress(
                        "target_attribution",
                        filename=filename,
                        promoted_labels=promoted_labels,
                        distinct_speakers=len(distinct_speakers),
                    )
                    if not any(t.get("is_target") for t in turns):
                        logger.warning(
                            "target attribution yielded zero target turns for "
                            "%s; upload will produce only identity documents",
                            filename,
                        )

            # Lone-speaker promotion (fallback after attribution). If a stored
            # reference audio was supplied and the upload is really a single
            # speaker, that speaker is the target even when the diarizer's label
            # did not literally contain ``target_speaker_label``. Per-chunk
            # namespacing means a genuinely single-speaker long upload no longer
            # collapses to one distinct label (each chunk yields
            # ``chunk_<n>.speaker_0``), so detect the single-speaker case by
            # stripping the chunk prefix and checking that every chunk contains
            # exactly one distinct raw label. This rescues the case where the
            # diarizer ignores or mangles the provided ``known_speaker_names``
            # label and attribution did not promote anyone.
            def _strip_chunk_prefix(label: str) -> str:
                text = str(label)
                if text.startswith("chunk_") and "." in text:
                    return text.split(".", 1)[1]
                return text

            raw_labels_by_chunk: Dict[int, set] = {}
            for turn in turns:
                raw_labels_by_chunk.setdefault(
                    int(turn.get("chunk_idx") or 0), set()
                ).add(_strip_chunk_prefix(turn["speaker"]))
            single_raw_speaker = bool(raw_labels_by_chunk) and all(
                len(raw_labels) == 1 for raw_labels in raw_labels_by_chunk.values()
            )
            if (
                single_raw_speaker
                and encoded_reference_audio is not None
                and published_diarization is None
                and turns
                and not any(t.get("is_target") for t in turns)
            ):
                logger.info(
                    "Single-speaker upload promoted to target via stored "
                    "reference audio (%d chunk(s))",
                    len(raw_labels_by_chunk),
                )
                for t in turns:
                    t["is_target"] = True
                    t["speaker"] = target_speaker_label
                turns = coalesce_segments_by_speaker(turns)
                distinct_speakers = {t["speaker"] for t in turns}

            # The avatar's own turns in this upload are voice-clone material for
            # every avatar: the diarizer has attributed the target's turns, so
            # their windows are cut from the audio (no second diarization) and
            # added to the corpus. An item that was just stored as the reference
            # has already contributed its whole target-only track above.
            if not voice_clip_collected_for_item:
                await _collect_voice_clips_from_target_turns(
                    runtime.context,
                    config,
                    user_id=user_id,
                    assistant_id=assistant_id,
                    media_type=media_type,
                    payload_uri=payload_uri,
                    filename=filename,
                    turns=turns,
                )

            # How the person moves, from the same video (video only; every
            # other media type returns at once inside). A further analysis
            # distilled into text beside the ones above.
            await _learn_motion_from_video(
                runtime.context,
                store,
                user_id=user_id,
                assistant_id=assistant_id,
                media_type=media_type,
                payload_uri=payload_uri,
                filename=filename,
                turns=turns,
            )

            if len(distinct_speakers) > 1:
                # Multiple speakers -> full dialogue processing. Outputs:
                # multi-turn adapter conversation, per-target quote Documents
                # (each carrying its preceding non-target turn as the prompt),
                # and biographical facts about the target from non-target turns.
                dialogue_payload = {
                    "segments": turns,
                    "target_name": avatar_target_name,
                }
                dialogue_media_item = {
                    "type": "dialogue",
                    "content": (diar_response or {}).get("text", ""),
                    "metadata": {
                        "filename": filename,
                        "user_id": user_id,
                        "assistant_id": assistant_id,
                        "source": (
                            metadata.get("source") or filename or f"{media_type}_upload"
                        ),
                        "diarization_model": (diar_response or {}).get("model"),
                        "namespace_filename": namespace_filename,
                    },
                }
                documents = await process_dialogue_json_to_documents(
                    dialogue_payload=dialogue_payload,
                    user_id=user_id,
                    assistant_id=assistant_id,
                    media_item=dialogue_media_item,
                )
                for d in documents:
                    d.metadata.setdefault("audio_filename", filename)
                    d.metadata["namespace_filename"] = namespace_filename
                all_documents.extend(documents)
                return all_documents

            if len(distinct_speakers) == 1:
                # Single speaker -> gate on whether it is the target.
                turn = turns[0]
                single_media_item = {
                    "type": "text",
                    "content": turn["text"],
                    "metadata": {
                        "filename": filename,
                        "user_id": user_id,
                        "assistant_id": assistant_id,
                        "source": (
                            metadata.get("source")
                            or filename
                            or f"{media_type}_transcription"
                        ),
                        "namespace_filename": namespace_filename,
                    },
                }
                if turn["is_target"]:
                    # The avatar's own speech: classify (monologue/tweets) into
                    # the quote namespace via the shared text classifier.
                    documents = await process_text_to_document(
                        metadata=single_media_item["metadata"],
                        user_id=user_id,
                        assistant_id=assistant_id,
                        media_item=single_media_item,
                        store=store,
                    )
                    # A lone target speaker also states facts about themself;
                    # extract them into ``identity`` so the monologue teaches
                    # the avatar self-knowledge, not only quotes.
                    documents = list(documents or []) + list(
                        await build_target_speech_identity_documents(
                            [turn],
                            user_id=user_id,
                            assistant_id=assistant_id,
                            media_item=single_media_item,
                            target_name=avatar_target_name,
                        )
                    )
                else:
                    # A non-target lone speaker: only biographical facts about
                    # the target, never quotes; no document if nothing is said
                    # about the target.
                    documents = await process_nontarget_text_to_identity_documents(
                        text_content=turn["text"],
                        user_id=user_id,
                        assistant_id=assistant_id,
                        media_item=single_media_item,
                        target_name=avatar_target_name,
                    )
                for d in documents:
                    d.metadata.setdefault("audio_filename", filename)
                    d.metadata["namespace_filename"] = namespace_filename
                all_documents.extend(documents)
                return all_documents

            # ---------------------------------------------------------------
            # No usable diarized segments: transcribe once and apply the same
            # is_target gate. Only a reference-audio upload (this upload IS the
            # target sample) is treated as the target; otherwise the speaker is
            # unidentified and yields biographical facts only. When the diarizer
            # call FAILED, nobody was resolved at all, so nothing here may be
            # presumed to be the avatar speaking.
            # ---------------------------------------------------------------
            try:
                fallback = await transcribe_audio(
                    audio_base64=payload_uri,
                    context=runtime.context,
                    filename=filename,
                )
                await record_speech_api_usage(
                    fallback, config, user_id, assistant_id
                )
                fallback_text = (fallback.get("text") or "").strip()
            except Exception as e:
                # A transcription API failure is a REAL error, not "no speech".
                # Surfacing it as status="error" makes convert_media_list_to_text_document
                # count it in items_error, emit an item_error progress event, and
                # report the file in failed_to_index_files for reprocessing —
                # instead of silently reporting the upload as completed. Transient
                # failures were already retried with backoff in _speech_call_with_retry;
                # reaching here means retries were exhausted or the error is permanent
                # (e.g. insufficient_quota), so the user must see it.
                logger.exception(
                    "Fallback transcription failed for %s: %s", filename, e
                )
                all_documents.append(
                    Document(
                        page_content=f"[{media_type.capitalize()} transcription failed: {e}]",
                        metadata={
                            "user_id": user_id,
                            "assistant_id": assistant_id,
                            "created_at": datetime.now(tz=timezone.utc).isoformat(),
                            "type": media_type,
                            "filename": filename,
                            "vectorstore_acceptable": False,
                            "status": "error",
                            "error": f"transcription_failed: {e}",
                            "namespace_filename": namespace_filename,
                        },
                    )
                )
                return all_documents

            if not fallback_text:
                # Transcription SUCCEEDED but produced no text (genuinely silent /
                # speechless audio). This is not an error — record it as such.
                all_documents.append(
                    Document(
                        page_content=f"[{media_type.capitalize()} transcription unavailable]",
                        metadata={
                            "user_id": user_id,
                            "assistant_id": assistant_id,
                            "created_at": datetime.now(tz=timezone.utc).isoformat(),
                            "type": media_type,
                            "filename": filename,
                            "vectorstore_acceptable": False,
                            "status": "transcription_unavailable",
                            "namespace_filename": namespace_filename,
                        },
                    )
                )
                return all_documents

            transcript_media_item = {
                "type": "text",
                "content": fallback_text,
                "metadata": {
                    "filename": filename,
                    "user_id": user_id,
                    "assistant_id": assistant_id,
                    "source": (
                        metadata.get("source")
                        or filename
                        or f"{media_type}_transcription"
                    ),
                    "namespace_filename": namespace_filename,
                },
            }
            # Treat as target speech when this IS the reference upload OR
            # when the user has previously registered a reference audio
            # (single-speaker uploads after registration are presumed to be
            # the target — same rationale as the lone-speaker promotion in
            # the diarized-segments branch above), and only when the diarizer
            # actually ran: a call that failed resolved nobody, so presuming
            # the target there would write every speaker in a multi-speaker
            # recording into the avatar's own words. The non-target identity-
            # facts path takes unidentified-speaker uploads, uploads with no
            # stored reference audio, and any recording the diarizer could not
            # read at all.
            if not diarization_failed and (
                reference_audio or encoded_reference_audio is not None
            ):
                documents = await process_text_to_document(
                    metadata=transcript_media_item["metadata"],
                    user_id=user_id,
                    assistant_id=assistant_id,
                    media_item=transcript_media_item,
                    store=store,
                )
            else:
                documents = await process_nontarget_text_to_identity_documents(
                    text_content=fallback_text,
                    user_id=user_id,
                    assistant_id=assistant_id,
                    media_item=transcript_media_item,
                    target_name=avatar_target_name,
                )
            for d in documents:
                d.metadata.setdefault("audio_filename", filename)
                d.metadata["namespace_filename"] = namespace_filename
            all_documents.extend(documents)
            return all_documents

        else:
            logger.warning(f"Unsupported media type: {media_type}")
            docs = [
                Document(
                    page_content=f"[Unsupported media type: {media_type}]",
                    metadata={
                        "type": media_type,
                        "status": "unsupported",
                        "namespace_filename": namespace_filename,
                    },
                )
            ]
            return docs

    except Exception as e:
        # ERROR DOCUMENT
        logger.error(f"Error processing media item: {e}")
        documents = [
            Document(
                page_content=f"[Error processing media: {str(e)}]",
                metadata={"type": media_type, "status": "error", "error": str(e)},
            )
        ]
        return documents
    finally:
        if leaf_acquired:
            semaphore.release()


async def _expand_url_media_item(
    media_item: Dict[str, Any],
    runtime: Runtime[GlobalContext],
    config: RunnableConfig,
    store: BaseStore,
    *,
    url: str,
    filename: str,
    namespace_filename: str,
    user_id: str,
    assistant_id: str,
    existing_namespaces: Optional[set] = None,
    semaphore: Optional["asyncio.Semaphore"] = None,
) -> List[Document]:
    """Expand a ``type="url"`` item (YouTube subs/audio, playlist, article, tweet,
    linktree) into Documents.

    Concurrency contract: a semaphore slot is held only around the heavy
    ``loader.load()`` call, never while awaiting the recursive children — children
    take their own slots, so the bounded pool can't deadlock. Each child carries
    its own ``namespace_filename`` (playlist entries: a uuid5 over
    ``{playlist_ns}::{video_ns}``, linktree: the child href); ones already present
    in ``existing_namespaces`` are
    skipped so a re-upload doesn't reprocess hundreds of indexed items.
    """
    if not url:
        return [
            Document(
                page_content="[Empty URL]",
                metadata={
                    "type": "url",
                    "status": "error",
                    "error": "empty_url",
                    "filename": filename,
                    "namespace_filename": namespace_filename,
                },
            )
        ]

    # Batch-wide "no single target": every detected speaker is the avatar. This
    # forces the YouTube loader past its subtitles fast-path onto the audio +
    # diarization path so the avatar's voice is actually transcribed (subtitles
    # carry no speaker turns), and is inherited by every expanded child below.
    parent_create_reference_media_from_playlist = bool(
        (media_item.get("metadata") or {}).get("create_reference_media_from_playlist")
    )
    parent_reference_media = bool(
        (media_item.get("metadata") or {}).get("reference_media")
    )
    parent_discovered_by_index_page_crawl = bool(
        (media_item.get("metadata") or {}).get("discovered_by_index_page_crawl")
    )
    parent_index_page_url = (media_item.get("metadata") or {}).get("index_page_url")

    loader = URLDocumentLoaderClass()
    if semaphore is not None:
        async with semaphore:
            expanded_items = await loader.load(
                url,
                user_id=user_id,
                assistant_id=assistant_id,
            )
    else:
        expanded_items = await loader.load(
            url,
            user_id=user_id,
            assistant_id=assistant_id,
        )

    if not expanded_items:
        return [
            Document(
                page_content=f"[URL produced no content: {url}]",
                metadata={
                    "type": "url",
                    "status": "error",
                    "error": "url_no_content",
                    "filename": filename,
                },
            )
        ]

    # A fetch that failed is reported and never read. ``URLDocumentLoaderClass.load``
    # answers a failed fetch with a placeholder item ("[URL fetch failed: ...]",
    # ``status`` "error"). Before 2026-12-12 the placeholder item was processed
    # like fetched text, so a YouTube refusal paid for one classification call
    # of the placeholder text before the error was reported.
    failed_fetch_documents = [
        Document(
            page_content=str(item.get("content") or f"[URL fetch failed: {url}]"),
            metadata={
                "type": "url",
                "status": "error",
                "error": str(
                    (item.get("metadata") or {}).get("error") or "url_fetch_failed"
                ),
                "filename": filename,
                "namespace_filename": namespace_filename,
            },
        )
        for item in expanded_items
        if (item.get("metadata") or {}).get("status") == "error"
    ]
    if failed_fetch_documents:
        expanded_items = [
            item
            for item in expanded_items
            if (item.get("metadata") or {}).get("status") != "error"
        ]
        if not expanded_items:
            return failed_fetch_documents

    existing = existing_namespaces or set()
    total_children = len(expanded_items)
    _emit_media_progress("expanding", url=url, total=total_children)

    # Resolve each child's namespace_filename, then drop ones already indexed.
    # Children (e.g. playlist videos) inherit the parent URL item's batch-wide
    # "no single target" flag so every expanded video is diarized with every
    # speaker treated as the target.
    pending: List[Dict[str, Any]] = []
    for item in expanded_items:
        child_meta = item.setdefault("metadata", {})
        if parent_create_reference_media_from_playlist:
            child_meta.setdefault("create_reference_media_from_playlist", True)
        if parent_reference_media:
            child_meta.setdefault("reference_media", True)
        if parent_discovered_by_index_page_crawl:
            child_meta.setdefault("discovered_by_index_page_crawl", True)
            if parent_index_page_url:
                child_meta.setdefault("index_page_url", parent_index_page_url)
        child_ns = child_meta.get("namespace_filename")
        if not child_ns:
            # A keyless child is the single logical content of THIS url item
            # (e.g. a video's subtitles or audio). Inherit the parent item's
            # namespace_filename so the content lands under the SAME key as the
            # item. This is what preserves a playlist entry's key (a uuid5 over
            # ``{playlist_ns}::{video_ns}``): deriving a fresh key from the
            # child's own URL here would collapse it to a video-only key and
            # lose the playlist grouping. For a standalone video/article the
            # parent key already equals the per-source key, so this is a no-op.
            child_ns = namespace_filename
            child_meta["namespace_filename"] = child_ns
        if child_ns in existing:
            _emit_media_progress(
                "skipped_existing",
                filename=child_meta.get("filename") or url,
                namespace_filename=child_ns,
            )
            continue
        pending.append(item)

    if not pending:
        return failed_fetch_documents

    async def _run_child(child_index: int, item: Dict[str, Any]) -> List[Document]:
        _emit_media_progress(
            "converting_child",
            current=child_index + 1,
            total=len(pending),
            filename=item.get("metadata", {}).get("filename") or url,
        )
        try:
            return await process_media_item_task(
                item,
                runtime,
                config,
                store,
                existing_namespaces=existing_namespaces,
                semaphore=semaphore,
            )
        except Exception as exc:
            child_filename = item.get("metadata", {}).get("filename") or url
            logger.exception(
                "URL child item processing failed for %s: %s",
                child_filename,
                exc,
            )
            # Surface the failure as an error Document (the same contract the
            # top-level _convert_one handler uses) so determine_media_type emits
            # an item_error progress event and the media job reports "error"
            # instead of silently completing with zero indexed documents.
            return [
                Document(
                    page_content=f"[Error processing URL child item: {exc}]",
                    metadata={
                        "status": "error",
                        "error": str(exc),
                        "filename": child_filename,
                    },
                )
            ]

    results = await asyncio.gather(
        *(_run_child(i, item) for i, item in enumerate(pending))
    )
    collected: List[Document] = list(failed_fetch_documents)
    for child_docs in results:
        if isinstance(child_docs, list):
            collected.extend(child_docs)
        elif child_docs is not None:
            collected.append(child_docs)

    # Propagate playlist context onto the produced Documents so the listing can
    # group videos under their playlist and the delete endpoint can target a
    # whole playlist. Only stamp when THIS item carries playlist context (i.e.
    # it is a playlist entry being expanded into its subs/audio content) and
    # never overwrite a child's own namespace_filename (already the uuid5 over
    # ``{playlist_ns}::{video_ns}`` inherited above).
    item_meta = media_item.get("metadata", {}) or {}
    if item_meta.get("playlist_url"):
        playlist_fields = {
            key: item_meta[key]
            for key in (
                "playlist_url",
                "playlist_namespace_filename",
                "playlist_title",
                "video_title",
            )
            if item_meta.get(key) is not None
        }
        for doc in collected:
            if isinstance(getattr(doc, "metadata", None), dict):
                for key, value in playlist_fields.items():
                    doc.metadata.setdefault(key, value)
    return collected


async def extract_media_from_message(
    state: GlobalState, runtime: Runtime[GlobalContext]
):

    logger.info(f"Extract_media_from_message NODE")
    if isinstance(runtime.context.user_ctx, dict):
        user_id = runtime.context.user_ctx.get("user_id", "")
    else:
        user_id = getattr(runtime.context.user_ctx, "user_id", "")

    if isinstance(runtime.context.assistant_ctx, dict):
        assistant_id = runtime.context.assistant_ctx.get("assistant_id", "")
    else:
        assistant_id = getattr(runtime.context.assistant_ctx, "assistant_id", "")

    messages = state.get("messages", [])

    if not messages:
        logger.warning("No messages found in state")
        return {"media_list": []}

    logger.info(f"Processing {len(messages)} messages")

    # Get the most recent HumanMessage
    recent_message = None
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            recent_message = msg
            break

    if not recent_message:
        logger.info("No HumanMessage found")
        return {"media_list": []}

    content = recent_message.content

    # Handle string content (no media)
    if isinstance(content, str):
        logger.info("Message contains only text, no media")
        return {"media_list": []}

    # Handle list content (may contain media)
    if isinstance(content, list):
        logger.info(f"Message content has {len(content)} items")

        # Extract media (skip first item if it's text)
        media_list = []
        for item in content:
            if isinstance(item, dict):
                item_type = item.get("type", "")

                # Skip pure text items
                if item_type == "text":
                    continue

                # Add media items
                if item_type in ["image", "image_url", "audio", "video", "url"]:
                    normalized = dict(item)
                    legacy_payload = normalized.pop("data", None)
                    if (
                        legacy_payload is not None
                        and not (normalized.get("base64_encoded_str") or "").strip()
                    ):
                        normalized["base64_encoded_str"] = legacy_payload
                    if "metadata" not in normalized or not isinstance(
                        normalized.get("metadata"), dict
                    ):
                        normalized["metadata"] = {}
                    normalized["metadata"]["user_id"] = user_id
                    normalized["metadata"]["assistant_id"] = assistant_id
                    media_list.append(normalized)
                    # EACH ITEM NEEDS USER_ID AND ASSISTANT_ID FROM CONTEXT
                    # user_id
                    # assistant_id

        logger.info(f"Extracted {len(media_list)} media items")
        return {"media_list": media_list}

    logger.warning(f"Unexpected content type: {type(content)}")
    return {"media_list": []}


# ---------------------------------------------------------------------------
# Adapter dataset writer
# ---------------------------------------------------------------------------


async def process_adapter_documents(
    state: GlobalState,
    runtime: Runtime[GlobalContext],
    config: RunnableConfig,
    store: BaseStore,
) -> Dict[str, Any]:
    """Build and persist the three adapter datasets into the runtime store.

    Datasets are written to the LangGraph cross-thread store (NOT disk), one
    entry per source file, keyed by ``source_uuid5 = uuid5(NAMESPACE_URL,
    source_filename)``. Each value is a wrapped dict holding the dataset as a
    JSONL string: ``{"jsonl", "source_filename", "row_count", "created_at"}``.

    Source kinds and outputs:

    * Quote Documents (``namespace == "quote"``, ``adapter_acceptable=True``):
      grouped by source filename. Each verbatim target quote is paired with its
      genuine preceding non-target turn (carried as ``adapter_prompt``); a
      synthetic prompt is generated ONLY where no genuine prompt exists. Via
      :func:`build_adapter_and_langsmith_for_quotes` this yields:
        - single-turn Q&A adapter rows -> ``(user_id, assistant_id,
          "q_and_a_adapter", source_uuid5)`` (for training adapters), and
        - LangSmith example rows -> ``(user_id, assistant_id,
          "langsmith_factual_q_and_a", source_uuid5)`` (for factual testing).

    * Dialogue Documents (``namespace == "adapter"``): the page_content is the
      role-converted ``{"messages": [...]}`` conversation. Genuine preceding
      user turns are reused as prompts (synthetic only where the target led) via
      :func:`pairs_from_conversation`, then formatted with
      :func:`llm_multiturn_dataset_one_conversation` into one conversation row ->
      ``(user_id, assistant_id, "multi_turn_dataset_adapter", source_uuid5)``
      (to attune adapter behaviour).

    Idempotent per source: the store key is the source uuid5, so rerunning a
    source overwrites its dataset entry rather than duplicating it.
    """

    logger.info("process_adapter_documents NODE")

    adapter_docs: List[Document] = list(
        state.get("documents_to_be_processed_for_adapter_training") or []
    )
    if not adapter_docs:
        logger.info("No adapter Documents queued; skipping")
        return {}

    # extract_user_id_assistant_id returns ({"user_id": ...}, {"assistant_id": ...}).
    user_state, assistant_state = await extract_user_id_assistant_id(config)
    user_id = user_state.get("user_id")
    assistant_id = assistant_state.get("assistant_id")

    # Lazy import so optional helpers don't slow the graph cold start.
    from src.anubis.utils.dataset.formatting import (
        build_adapter_and_langsmith_for_quotes,
        llm_multiturn_dataset_one_conversation,
        pairs_from_conversation,
    )

    def _source_of(d: Document) -> str:
        """Source-file label that ties a doc's datasets to one store key."""
        return (
            d.metadata.get("filename")
            or d.metadata.get("original_source")
            or d.metadata.get("source")
            or "unknown"
        )

    async def _store_dataset(
        dataset_type: str,
        source_filename: str,
        source_uuid5: str,
        rows: List[Dict[str, Any]],
    ) -> None:
        """Persist one dataset as a JSON string value under its namespace."""
        if not rows:
            return
        # jsonl = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
        json_str = json.dumps(rows)
        try:
            await store.aput(
                (user_id, assistant_id, dataset_type, source_uuid5),
                key=source_uuid5,
                value={
                    "value": json_str,
                    "source_filename": source_filename,
                    "row_count": len(rows),
                    "created_at": datetime.now(tz=timezone.utc).isoformat(),
                },
            )
            logger.info(
                "Stored %d %s rows -> (%s, %s, %s, %s)",
                len(rows),
                dataset_type,
                user_id,
                assistant_id,
                dataset_type,
                source_uuid5,
            )
        except Exception as exc:  # pragma: no cover - operator log only
            logger.warning(
                "Failed to store %s dataset for %s: %s",
                dataset_type,
                source_filename,
                exc,
            )

    # ------------------------------------------------------------------
    # 1) Quote Documents -> Q&A adapter dataset + LangSmith factual dataset.
    #    Grouped by source so each file becomes one store entry per dataset.
    #    Genuine ``adapter_prompt`` is reused; synthetic prompts fill only gaps.
    # ------------------------------------------------------------------
    quote_docs = [
        d
        for d in adapter_docs
        if d.metadata.get("namespace") == "quote"
        and d.metadata.get("adapter_acceptable") is True
        and (d.page_content or "").strip()
    ]
    grouped_quotes: Dict[str, List[Document]] = {}
    for d in quote_docs:
        grouped_quotes.setdefault(_source_of(d), []).append(d)

    for source_filename, docs_for_source in grouped_quotes.items():
        source_uuid5 = str(uuid5(NAMESPACE_URL, source_filename))
        quotes = [d.page_content.strip() for d in docs_for_source]
        prompts = [d.metadata.get("adapter_prompt") for d in docs_for_source]
        try:
            adapter_rows, langsmith_rows = await build_adapter_and_langsmith_for_quotes(
                quotes=quotes,
                dataset_source_filename=source_filename,
                prompts=prompts,
            )
        except Exception as exc:
            logger.exception(
                "Adapter+LangSmith builder failed for %s: %s; skipping source",
                source_filename,
                exc,
            )
            continue

        adapter_rows_prompt_completion_format = [
            {
                "prompt": message["messages"][0]["content"],
                "completion": message["messages"][1]["content"],
            }
            for message in adapter_rows
        ]

        await _store_dataset(
            "q_and_a_adapter",
            source_filename,
            source_uuid5,
            adapter_rows_prompt_completion_format,
        )
        await _store_dataset(
            "langsmith_factual_q_and_a",
            source_filename,
            source_uuid5,
            langsmith_rows,
        )

    # ------------------------------------------------------------------
    # 2) Dialogue Documents -> multi-turn adapter dataset (one conversation).
    #    Each role-converted conversation reuses genuine user turns as prompts;
    #    a synthetic prompt is generated only where the target led.
    # ------------------------------------------------------------------
    dialogue_docs = [
        d for d in adapter_docs if d.metadata.get("namespace") == "adapter"
    ]
    grouped_dialogue: Dict[str, List[Document]] = {}
    for d in dialogue_docs:
        grouped_dialogue.setdefault(_source_of(d), []).append(d)

    for source_filename, docs_for_source in grouped_dialogue.items():
        source_uuid5 = str(uuid5(NAMESPACE_URL, source_filename))
        conversation_rows: List[Dict[str, Any]] = []
        for d in docs_for_source:
            try:
                payload = json.loads(d.page_content)
            except Exception:
                payload = {"messages": d.metadata.get("messages") or []}
            messages = payload.get("messages") or []
            if not messages:
                continue
            try:
                question_list, answer_list = await pairs_from_conversation(messages)
                if not answer_list:
                    continue
                conversation_rows.append(
                    llm_multiturn_dataset_one_conversation(
                        question_list=question_list, answer_list=answer_list
                    )
                )
            except Exception as exc:
                logger.warning(
                    "Multi-turn build failed for %s: %s",
                    source_filename,
                    exc,
                )
        await _store_dataset(
            "multi_turn_dataset_adapter",
            source_filename,
            source_uuid5,
            conversation_rows,
        )

    # Clear the adapter buffer of what we just processed (append-reducer
    # semantics: an empty list would leave processed docs queued).
    return {
        "documents_to_be_processed_for_adapter_training": "delete",
    }
