"""Feed the voice model from media added in the Voice section.

A file or link added in the Voice section is a deliberate statement from the
owner: this recording is the avatar speaking, and the audible voice should
change to include the recording. Two cases arrive here.

**New media** goes through the ordinary media pipeline, which diarizes the
recording once against the stored reference clip, indexes the transcript, and
cuts the avatar's turns into the voice corpus on the way.

**Media the avatar already holds** is the case this module exists for. The
ordinary pipeline skips an item whose key is already indexed, and before
2026-09-03 the pipeline indexed media without collecting any voice at all, so
an avatar can hold hours of the person speaking and still have zero seconds of
voice. The earlier diarization is already in the store: every speaker turn of a
diarized recording was written as a ``quote`` document carrying ``start``,
``end`` and ``is_target``. So the avatar's windows are read back from those
stored documents, the audio is fetched again, the windows are cut with
``cut_target_turns_to_mp3_data_uri``, and the clip goes to ``add_voice_clip``.
No diarizer call is made, and no transcript document is written to the store,
because the transcript documents already exist and every store row is embedded.

**A recording of short vocalizations** ("Hey!", "Listen!") is the exception to
reading the stored turns: a diarizer attributes transcribed words, so one-word
shouts come back as a second of speaker turns. When no other speaker was heard
and the short stretches of sound hold far more than the diarizer attributed
(``short_vocalizations_replace_diarized_turns``), the short stretches of sound
are cut instead, and a shorter reference clip of the same recording is replaced
by the leading short vocalizations.

A Voice-section upload builds the instant clone from
``VOICE_UPLOAD_INSTANT_VOICE_CLONE_MINIMUM_SECONDS`` (default 10), not from the
ordinary minimum of 60 seconds.

When a Voice-section batch adds speech to an avatar whose instant clone already
exists, ``finish_voice_upload_batch`` rebuilds the clone preferring the newest
clips, so the recording the owner just added is what the avatar sounds like.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

VOICE_UPLOAD_CLIP_SOURCE = "voice_upload"
"""``avatar_voice_clips.source`` for speech added from the Voice section."""

_STORED_TURN_NAMESPACES = ("quote", "identity")
_STORE_SEARCH_LIMIT = 100_000

ProgressEmitter = Callable[[dict[str, Any]], None]

MINIMUM_VOCALIZATION_SECONDS = 3.0
"""Least seconds of short vocalizations worth taking in place of the diarized turns."""
DEFAULT_VOICE_UPLOAD_INSTANT_MINIMUM_SECONDS = 10.0
"""Default of ``VOICE_UPLOAD_INSTANT_VOICE_CLONE_MINIMUM_SECONDS``."""
VOCALIZATION_TO_DIARIZED_RATIO = 2.0
"""The short vocalizations must hold this many times the diarized seconds to replace the diarized turns."""


class VoiceUploadError(RuntimeError):
    """A Voice-section item that produced no speech of the avatar, with the reason."""


def _document_metadata(item: Any) -> dict[str, Any]:
    value = getattr(item, "value", None) or {}
    document = value.get("document") if isinstance(value, dict) else None
    if not isinstance(document, dict):
        return {}
    kwargs = document.get("kwargs") or {}
    metadata = kwargs.get("metadata") if isinstance(kwargs, dict) else None
    return metadata if isinstance(metadata, dict) else {}


async def stored_speaker_turns(
    store: Any,
    *,
    user_id: str,
    assistant_id: str,
    namespace_filename: str,
) -> tuple[list[dict[str, Any]], int]:
    """Return ``(turns of the avatar, count of turns of other speakers)`` stored for the item.

    Reads the ``quote`` and ``identity`` documents stored under the item's key.
    A turn of the avatar is a document the diarizer attributed to the avatar
    (``is_target`` true) that carries a ``start`` and an ``end``. Duplicate
    windows (one turn chunked into several documents) are merged later by
    ``target_windows``. A turn of another speaker is a document carrying a
    ``start`` and an ``end`` that the diarizer did not attribute to the avatar.
    """
    turns: list[dict[str, Any]] = []
    other_speaker_turn_count = 0
    for namespace in _STORED_TURN_NAMESPACES:
        items = await store.asearch(
            (user_id, assistant_id, namespace, namespace_filename),
            limit=_STORE_SEARCH_LIMIT,
        )
        for item in items or []:
            metadata = _document_metadata(item)
            start = metadata.get("start")
            end = metadata.get("end")
            if start is None or end is None:
                continue
            if metadata.get("is_target") is not True:
                other_speaker_turn_count += 1
                continue
            turns.append({"start": start, "end": end, "is_target": True})
    return turns, other_speaker_turn_count


async def stored_target_turns(
    store: Any,
    *,
    user_id: str,
    assistant_id: str,
    namespace_filename: str,
) -> list[dict[str, Any]]:
    """Return the avatar's diarized turns recorded when the item was first processed."""
    turns, _other_speaker_turn_count = await stored_speaker_turns(
        store,
        user_id=user_id,
        assistant_id=assistant_id,
        namespace_filename=namespace_filename,
    )
    return turns


def _seconds_of(turns: list[dict[str, Any]]) -> float:
    from src.anubis.utils.voice.clips import target_windows

    return sum(end - start for start, end in target_windows(turns))


def short_vocalizations_replace_diarized_turns(
    *,
    diarized_seconds: float,
    vocalization_seconds: float,
    other_speaker_turn_count: int,
) -> bool:
    """Decide whether the short stretches of sound are the voice, not the diarized turns.

    A diarizer attributes transcribed words. A recording of one-word shouts
    ("Hey!", "Listen!") comes back with a second of speaker turns although the
    voice is audible for half a minute (the Navi voice clips, 2026-12-12: 1.05 s
    attributed of about 36 s of sound). The short stretches of sound are used
    when no other speaker was heard in the recording, the short stretches hold
    at least ``MINIMUM_VOCALIZATION_SECONDS``, and the short stretches hold at
    least ``VOCALIZATION_TO_DIARIZED_RATIO`` times what the diarizer attributed.
    """
    if other_speaker_turn_count > 0:
        return False
    if vocalization_seconds < MINIMUM_VOCALIZATION_SECONDS:
        return False
    return vocalization_seconds >= VOCALIZATION_TO_DIARIZED_RATIO * diarized_seconds


def _is_youtube_link(url: str) -> bool:
    from urllib.parse import urlparse

    from src.anubis.utils.classes.URLDocumentLoaderClass import _YOUTUBE_HOSTS

    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in _YOUTUBE_HOSTS


async def audio_for_voice_upload(media_file: dict[str, Any]) -> str:
    """Return the item's audio track as a data URI, without any transcription.

    An uploaded audio file is used as sent; an uploaded video has the audio
    track extracted; a YouTube link has the audio downloaded again. Anything
    else carries no speech to clone.
    """
    from src.anubis.utils.utility import extract_video_audio_b64

    content_type = str(media_file.get("content_type") or "").lower()
    encoded_media = str(media_file.get("base64_encoded_str") or "")
    filename = media_file.get("filename")
    if encoded_media and content_type.startswith("audio/"):
        return encoded_media
    if encoded_media and content_type.startswith("video/"):
        audio_data_uri, _audio_filename = await asyncio.to_thread(
            extract_video_audio_b64, encoded_media, filename
        )
        return audio_data_uri
    link = str(
        media_file.get("page_url")
        or media_file.get("audio_url")
        or media_file.get("video_url")
        or ""
    )
    if link and _is_youtube_link(link):
        from src.anubis.utils.classes.URLDocumentLoaderClass import (
            _download_youtube_audio_b64,
        )

        audio_data_uri, _suffix = await _download_youtube_audio_b64(link)
        if not audio_data_uri:
            raise VoiceUploadError(f"Could not download the audio of {link}.")
        return audio_data_uri
    raise VoiceUploadError(
        f"{filename or 'This item'} is not audio or video, so the item carries no voice."
    )


def voice_upload_instant_minimum_seconds(context: Any) -> float:
    """Return the seconds of speech a Voice-section upload needs to build the instant clone.

    ``VOICE_UPLOAD_INSTANT_VOICE_CLONE_MINIMUM_SECONDS``, never above the
    ordinary minimum (``ELEVENLABS_INSTANT_VOICE_CLONE_MINIMUM_SECONDS``).
    """
    from src.anubis.utils.voice.corpus import VoiceThresholds

    ordinary_minimum_seconds = VoiceThresholds.from_context(context).instant_minimum
    try:
        configured_seconds = float(
            getattr(context, "voice_upload_instant_voice_clone_minimum_seconds", None)
            or DEFAULT_VOICE_UPLOAD_INSTANT_MINIMUM_SECONDS
        )
    except (TypeError, ValueError):
        configured_seconds = DEFAULT_VOICE_UPLOAD_INSTANT_MINIMUM_SECONDS
    return min(ordinary_minimum_seconds, configured_seconds)


async def _lengthen_reference_clip_from_short_vocalizations(
    store: Any,
    context: Any,
    *,
    user_id: str,
    assistant_id: str,
    audio_data_uri: str,
    vocalization_turns: list[dict[str, Any]],
    filename: Any,
    namespace_filename: str,
) -> float:
    """Replace a shorter reference clip of the same recording with the leading short vocalizations.

    The reference clip promoted from a recording of one-word shouts was cut from
    the diarized turns and holds about a second. The leading short
    vocalizations, up to ``REFERENCE_AUDIO_CLIP_MAX_SECONDS``, replace that
    reference clip. A reference clip from another recording, and a reference
    clip already as long, is left alone. Returns the seconds of the new
    reference clip, or zero when nothing was replaced; never raises.
    """
    from src.anubis.utils.voice.clips import (
        cut_target_turns_to_mp3_data_uri,
        turns_within_seconds,
    )
    from src.anubis.utils.voice.reference_audio import (
        read_reference_audio,
        store_reference_audio,
    )

    try:
        existing_reference = await read_reference_audio(store, user_id, assistant_id)
        if existing_reference is not None and (
            existing_reference.get("namespace_filename") != namespace_filename
        ):
            return 0.0
        maximum_reference_seconds = float(
            getattr(context, "reference_audio_clip_max_seconds", None) or 10.0
        )
        reference_turns = turns_within_seconds(
            vocalization_turns, maximum_reference_seconds
        )
        existing_seconds = float(
            (existing_reference or {}).get("duration_seconds") or 0.0
        )
        if _seconds_of(reference_turns) <= existing_seconds:
            return 0.0
        reference_data_uri, reference_seconds = await cut_target_turns_to_mp3_data_uri(
            audio_data_uri, reference_turns
        )
        if not reference_data_uri or reference_seconds <= existing_seconds:
            return 0.0
        await store_reference_audio(
            store,
            user_id=user_id,
            assistant_id=assistant_id,
            audio_data_uri=reference_data_uri,
            transcript_text=str(
                (existing_reference or {}).get("transcript_text") or ""
            ),
            filename=filename,
            namespace_filename=namespace_filename,
            duration_seconds=reference_seconds,
            source="upload",
            replace=True,
        )
        logger.info(
            "Reference audio for %s lengthened from %.1fs to %.1fs of short vocalizations",
            assistant_id,
            existing_seconds,
            reference_seconds,
        )
        return reference_seconds
    except Exception as reference_error:  # noqa: BLE001 - the voice clip still counts
        logger.warning(
            "Could not lengthen the reference audio of %s: %s",
            assistant_id,
            reference_error,
        )
        return 0.0


async def collect_voice_from_indexed_item(
    store: Any,
    context: Any,
    *,
    user_id: str,
    assistant_id: str,
    media_file: dict[str, Any],
    avatar_name: str = "",
    is_personal_avatar: bool = False,
    emit: ProgressEmitter | None = None,
    repository: Any = None,
) -> float:
    """Cut the avatar's already-diarized turns from an indexed item into the voice corpus.

    Returns the seconds added. Raises ``VoiceUploadError`` with a sentence the
    owner can act on when the item yields no speech of the avatar.
    """
    from src.anubis.utils.media_assets import get_media_asset_repository
    from src.anubis.utils.voice.clips import (
        cut_target_turns_to_mp3_data_uri,
        short_vocalization_turns,
        target_windows,
    )
    from src.anubis.utils.voice.corpus import (
        active_instant_voice_id,
        add_voice_clip,
        forget_document_clips,
        voice_configured,
    )

    speaker_name = avatar_name or "the avatar"
    voice_repository = repository or get_media_asset_repository()
    if voice_repository is None or not voice_configured(context):
        raise VoiceUploadError("Voice cloning is not configured on this server.")

    namespace_filename = str(media_file.get("namespace_filename") or "")
    filename = media_file.get("filename")
    turns, other_speaker_turn_count = await stored_speaker_turns(
        store,
        user_id=user_id,
        assistant_id=assistant_id,
        namespace_filename=namespace_filename,
    )
    no_speech_error = VoiceUploadError(
        f"No speech of {speaker_name} was found when {filename} was first "
        "processed, so there is nothing to add to the voice."
    )
    if not target_windows(turns) and other_speaker_turn_count > 0:
        raise no_speech_error

    audio_data_uri = await audio_for_voice_upload(media_file)
    vocalization_turns = await short_vocalization_turns(audio_data_uri)
    uses_short_vocalizations = short_vocalizations_replace_diarized_turns(
        diarized_seconds=_seconds_of(turns),
        vocalization_seconds=_seconds_of(vocalization_turns),
        other_speaker_turn_count=other_speaker_turn_count,
    )
    if uses_short_vocalizations:
        logger.info(
            "Voice upload of %s: the diarizer attributed %.1fs and the short "
            "vocalizations hold %.1fs; cutting the short vocalizations",
            filename,
            _seconds_of(turns),
            _seconds_of(vocalization_turns),
        )
        turns = vocalization_turns
        # The clip cut from the diarized turns of the same recording is replaced,
        # not added to: the short vocalizations already contain that speech.
        await forget_document_clips(
            voice_repository,
            user_id=user_id,
            assistant_id=assistant_id,
            source_document_name=str(filename or ""),
        )
    elif not target_windows(turns):
        raise no_speech_error

    if emit is not None:
        emit(
            {
                "stage": "voice_reusing_short_vocalizations"
                if uses_short_vocalizations
                else "voice_reusing_diarization",
                "turns": len(turns),
            }
        )
    clip_data_uri, clip_seconds = await cut_target_turns_to_mp3_data_uri(
        audio_data_uri, turns
    )
    if not clip_data_uri or clip_seconds <= 0:
        raise VoiceUploadError(
            f"The speech of {speaker_name} could not be cut from {filename}."
        )
    if uses_short_vocalizations:
        await _lengthen_reference_clip_from_short_vocalizations(
            store,
            context,
            user_id=user_id,
            assistant_id=assistant_id,
            audio_data_uri=audio_data_uri,
            vocalization_turns=turns,
            filename=filename,
            namespace_filename=namespace_filename,
        )

    record = await add_voice_clip(
        voice_repository,
        context,
        user_id=user_id,
        assistant_id=assistant_id,
        audio_data_uri=clip_data_uri,
        duration_seconds=clip_seconds,
        source=VOICE_UPLOAD_CLIP_SOURCE,
        source_document_name=filename,
        is_personal_avatar=is_personal_avatar,
        avatar_name=avatar_name,
        instant_minimum_seconds=voice_upload_instant_minimum_seconds(context),
    )
    if emit is not None:
        emit(
            {
                "stage": "voice_clip_collected",
                "seconds": clip_seconds,
                "collected_seconds": float(record.get("collected_seconds") or 0.0),
            }
        )
        if active_instant_voice_id(record, context):
            emit({"stage": "instant_clone_created"})
    logger.info(
        "Voice upload of %s added %.1fs to %s from the stored diarization",
        filename,
        clip_seconds,
        assistant_id,
    )
    return clip_seconds


async def instant_voice_before_batch(
    assistant_id: str, *, repository: Any = None, context: Any = None
) -> str | None:
    """Return the active provider's instant clone id before a Voice-section batch runs."""
    from src.anubis.utils.media_assets import get_media_asset_repository
    from src.anubis.utils.voice.corpus import active_instant_voice_id

    voice_repository = repository or get_media_asset_repository()
    if voice_repository is None:
        return None
    voice_record = await voice_repository.get_voice(assistant_id)
    return active_instant_voice_id(voice_record, context)


async def finish_voice_upload_batch(
    context: Any,
    *,
    user_id: str,
    assistant_id: str,
    avatar_name: str,
    seconds_added: float,
    instant_voice_id_before: str | None,
    repository: Any = None,
    rebuild: Callable[..., Awaitable[dict[str, Any]]] | None = None,
) -> dict[str, Any] | None:
    """Make the audible voice include the speech a Voice-section batch added.

    A clone that did not exist before the batch was built from the batch's own
    clips by ``add_voice_clip``, so nothing more is needed. A clone that did
    exist is rebuilt once, preferring the newest clips, because
    ``ensure_instant_voice`` never retrains an existing clone on its own.
    Returns the voice record after a rebuild, or ``None`` when no rebuild ran.
    """
    from src.anubis.utils.media_assets import get_media_asset_repository
    from src.anubis.utils.voice.corpus import rebuild_instant_voice, voice_configured

    if seconds_added <= 0 or not instant_voice_id_before:
        return None
    voice_repository = repository or get_media_asset_repository()
    if voice_repository is None or not voice_configured(context):
        return None
    rebuild_voice = rebuild or rebuild_instant_voice
    try:
        rebuilt_record = await rebuild_voice(
            voice_repository,
            context,
            user_id=user_id,
            assistant_id=assistant_id,
            avatar_name=avatar_name,
            newest_first=True,
        )
    except Exception as rebuild_error:  # noqa: BLE001 - the clips are already stored
        logger.warning(
            "Rebuilding the instant voice of %s after a voice upload failed: %s",
            assistant_id,
            rebuild_error,
        )
        return None
    logger.info(
        "Rebuilt the instant voice of %s after a voice upload added %.1fs",
        assistant_id,
        seconds_added,
    )
    return rebuilt_record
