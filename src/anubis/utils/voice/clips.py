"""Cut the target speaker's turns out of an already-diarized recording.

``isolate_dominant_speaker_audio_b64`` diarizes and cuts in one step, which is
right for a reference upload but would run the diarizer a second time on an
ordinary upload whose turns are already known. This module does only the
cutting: given the audio and the turns the media pipeline has already
attributed, it concatenates the target's windows (with short fades, like the
non-reference branch of the isolator) into one mp3 data URI and reports its
duration. moviepy + ffmpeg work is synchronous, so the whole thing runs in a
worker thread.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import subprocess
import tempfile
from typing import Any

logger = logging.getLogger(__name__)

_FADE_SECONDS = 0.025
_MINIMUM_WINDOW_SECONDS = 0.3

# Short vocalizations ("Hey!", "Listen!"): a diarizer attributes transcribed
# words, so a recording of one-word shouts comes back with almost no speaker
# turns although the voice is audible throughout. The stretches of sound between
# silences are read from the audio instead.
SILENCE_THRESHOLD_DECIBELS = -35.0
"""Sound below this level counts as silence between two vocalizations."""
MINIMUM_SILENCE_SECONDS = 0.25
"""A quieter stretch shorter than this stays inside one vocalization."""
MAXIMUM_VOCALIZATION_SECONDS = 6.0
"""A stretch of unbroken sound longer than this is music or noise, not a short vocalization."""

_SILENCE_START_PATTERN = re.compile(r"silence_start:\s*(-?[0-9.]+)")
_SILENCE_END_PATTERN = re.compile(r"silence_end:\s*(-?[0-9.]+)")
_DURATION_PATTERN = re.compile(r"Duration:\s*(\d+):(\d+):([0-9.]+)")


def _decode_to_temp_file(audio_data_uri: str) -> str:
    header, _, encoded = str(audio_data_uri).partition(",")
    mime_type = header[5:].split(";", 1)[0] or "audio/mpeg"
    suffix = ".wav" if "wav" in mime_type else ".m4a" if "mp4" in mime_type else ".mp3"
    payload = base64.b64decode(encoded)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(payload)
        return handle.name


def target_windows(turns: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """Return the ``(start, end)`` windows of the target's turns, merged and ordered."""
    windows: list[tuple[float, float]] = []
    for turn in turns:
        if not turn.get("is_target"):
            continue
        try:
            start = float(turn.get("start"))
            end = float(turn.get("end"))
        except (TypeError, ValueError):
            continue
        if end - start < _MINIMUM_WINDOW_SECONDS:
            continue
        windows.append((start, end))
    windows.sort()
    merged: list[tuple[float, float]] = []
    for start, end in windows:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def windows_between_silences(
    silences: list[tuple[float, float]], total_seconds: float
) -> list[tuple[float, float]]:
    """Return the ``(start, end)`` windows of sound left between ``silences``."""
    windows: list[tuple[float, float]] = []
    cursor = 0.0
    for silence_start, silence_end in sorted(silences):
        silence_start = max(0.0, min(silence_start, total_seconds))
        if silence_start > cursor:
            windows.append((cursor, silence_start))
        cursor = max(cursor, min(silence_end, total_seconds))
    if total_seconds > cursor:
        windows.append((cursor, total_seconds))
    return windows


def short_vocalization_windows(
    sounding_windows: list[tuple[float, float]],
    *,
    maximum_seconds: float = MAXIMUM_VOCALIZATION_SECONDS,
) -> list[tuple[float, float]]:
    """Keep the windows of sound that are short enough to be one vocalization.

    A window shorter than the clip cutter keeps, or longer than
    ``maximum_seconds`` (a music bed, an unbroken noise), is dropped.
    """
    return [
        (start, end)
        for start, end in sounding_windows
        if _MINIMUM_WINDOW_SECONDS <= end - start <= maximum_seconds
    ]


def parse_silence_report(report_text: str) -> tuple[list[tuple[float, float]], float]:
    """Read ``(silences, total seconds)`` from the ``silencedetect`` output of ffmpeg."""
    total_seconds = 0.0
    duration_match = _DURATION_PATTERN.search(report_text)
    if duration_match:
        hours, minutes, seconds = duration_match.groups()
        total_seconds = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    silence_starts = [
        float(match) for match in _SILENCE_START_PATTERN.findall(report_text)
    ]
    silence_ends = [float(match) for match in _SILENCE_END_PATTERN.findall(report_text)]
    silences = list(zip(silence_starts, silence_ends, strict=False))
    if len(silence_starts) > len(silence_ends):
        # The recording ends inside a silence: ffmpeg reports no end for that silence.
        silences.append((silence_starts[-1], total_seconds))
    return silences, total_seconds


async def short_vocalization_turns(audio_data_uri: str) -> list[dict[str, Any]]:
    """Return the short stretches of sound of a recording as target turns.

    Each turn is ``{"start", "end", "is_target": True}``, the shape
    ``cut_target_turns_to_mp3_data_uri`` cuts. Returns an empty list when ffmpeg
    fails; never raises.
    """

    def _detect() -> list[dict[str, Any]]:
        source_path = _decode_to_temp_file(audio_data_uri)
        try:
            completed = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-nostdin",
                    "-i",
                    source_path,
                    "-af",
                    f"silencedetect=noise={SILENCE_THRESHOLD_DECIBELS}dB"
                    f":d={MINIMUM_SILENCE_SECONDS}",
                    "-f",
                    "null",
                    "-",
                ],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        finally:
            try:
                os.unlink(source_path)
            except OSError:
                pass
        silences, total_seconds = parse_silence_report(completed.stderr or "")
        if total_seconds <= 0:
            return []
        return [
            {"start": start, "end": end, "is_target": True}
            for start, end in short_vocalization_windows(
                windows_between_silences(silences, total_seconds)
            )
        ]

    try:
        return await asyncio.to_thread(_detect)
    except Exception as detection_error:  # noqa: BLE001 - never fail the upload
        logger.warning("Could not read the short vocalizations: %s", detection_error)
        return []


def turns_within_seconds(
    turns: list[dict[str, Any]], maximum_seconds: float
) -> list[dict[str, Any]]:
    """Return the leading turns whose summed length stays within ``maximum_seconds``."""
    kept_turns: list[dict[str, Any]] = []
    kept_seconds = 0.0
    for start, end in target_windows(turns):
        if kept_seconds + (end - start) > maximum_seconds:
            break
        kept_turns.append({"start": start, "end": end, "is_target": True})
        kept_seconds += end - start
    return kept_turns


async def cut_target_turns_to_mp3_data_uri(
    audio_data_uri: str, turns: list[dict[str, Any]]
) -> tuple[str | None, float]:
    """Return ``(mp3 data URI, seconds)`` of the target's speech, or ``(None, 0)``."""
    windows = target_windows(turns)
    if not windows:
        return None, 0.0

    def _produce() -> tuple[str | None, float]:
        from moviepy import AudioFileClip
        from moviepy.audio.AudioClip import concatenate_audioclips
        from moviepy.audio.fx import AudioFadeIn, AudioFadeOut

        source_path = _decode_to_temp_file(audio_data_uri)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as handle:
            output_path = handle.name
        clip = AudioFileClip(source_path)
        pieces = []
        try:
            total = float(clip.duration or 0.0)
            kept_seconds = 0.0
            for start, end in windows:
                end = min(end, total) if total else end
                if end - start < _MINIMUM_WINDOW_SECONDS:
                    continue
                piece = clip.subclipped(start, end)
                fade = min(_FADE_SECONDS, (end - start) / 4)
                if fade > 0:
                    piece = piece.with_effects([AudioFadeIn(fade), AudioFadeOut(fade)])
                pieces.append(piece)
                kept_seconds += end - start
            if not pieces:
                return None, 0.0
            glued = concatenate_audioclips(pieces)
            try:
                glued.write_audiofile(output_path, codec="mp3", logger=None)
            finally:
                glued.close()
            with open(output_path, "rb") as handle:
                encoded = base64.b64encode(handle.read()).decode("ascii")
            return f"data:audio/mpeg;base64,{encoded}", kept_seconds
        finally:
            for piece in pieces:
                try:
                    piece.close()
                except Exception:  # noqa: BLE001
                    pass
            clip.close()
            for path in (source_path, output_path):
                try:
                    os.unlink(path)
                except OSError:
                    pass

    try:
        return await asyncio.to_thread(_produce)
    except Exception as cut_error:  # noqa: BLE001 - never fail the upload
        logger.warning("Could not cut target turns for the voice corpus: %s", cut_error)
        return None, 0.0
