"""A Voice-section recording of short vocalizations feeds the voice and the reference clip.

Pinned down:

- **The stretches of sound between silences are read from the ffmpeg report**, and
  a stretch too long to be one vocalization (a music bed) is dropped.
- **The short vocalizations replace the diarized turns** only when no other
  speaker was heard and the short vocalizations hold far more than the diarizer
  attributed (the Navi voice clips, 2026-12-12: 1.05 s attributed of 36 s of sound).
- **The earlier one-second clip of the same recording is replaced**, the instant
  clone is built from the Voice-section minimum, and the one-second reference
  clip is replaced by the leading short vocalizations.
"""

import base64
from types import SimpleNamespace

import pytest

from src.anubis.utils.media_assets.repository import InMemoryMediaAssetRepository
from src.anubis.utils.voice import clips, corpus, elevenlabs_client, voice_upload

USER_ID = "auth0-user"
ASSISTANT_ID = "assistant-navi"
NAMESPACE_FILENAME = "246f014e-d370-5c50-9a8e-750ba5b242b0"
FILENAME = "https://www.youtube.com/watch?v=Ib5QwG4ScFI"
AUDIO_DATA_URI = "data:audio/mpeg;base64," + base64.b64encode(b"recording").decode()
CUT_CLIP_DATA_URI = "data:audio/mpeg;base64," + base64.b64encode(b"navi").decode()

SILENCE_REPORT = """
  Duration: 00:00:10.00, start: 0.000000, bitrate: 93 kb/s
[silencedetect @ 0x1] silence_start: 0
[silencedetect @ 0x1] silence_end: 1.5 | silence_duration: 1.5
[silencedetect @ 0x1] silence_start: 2.25
[silencedetect @ 0x1] silence_end: 4 | silence_duration: 1.75
[silencedetect @ 0x1] silence_start: 4.1
[silencedetect @ 0x1] silence_end: 6 | silence_duration: 1.9
[silencedetect @ 0x1] silence_start: 9
"""


def _context(**overrides):
    values = dict(
        elevenlabs_api_key="sk-test",
        elevenlabs_instant_voice_clone_minimum_seconds=60,
        elevenlabs_instant_voice_clone_target_seconds=120,
        elevenlabs_professional_voice_clone_minimum_seconds=1800,
        elevenlabs_professional_voice_clone_maximum_seconds=10800,
        voice_upload_instant_voice_clone_minimum_seconds=10,
        reference_audio_clip_max_seconds=10.0,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _stored_turn(**metadata):
    return SimpleNamespace(
        namespace=(USER_ID, ASSISTANT_ID, "quote", NAMESPACE_FILENAME),
        value={"document": {"kwargs": {"page_content": "Hey!", "metadata": metadata}}},
    )


class _FakeStore:
    def __init__(self, documents):
        self.documents = documents

    async def asearch(self, namespace_prefix, *, limit=10, **_ignored):
        return [
            document
            for document in self.documents
            if tuple(document.namespace[: len(namespace_prefix)])
            == tuple(namespace_prefix)
        ][:limit]


@pytest.fixture
def instant_clones(monkeypatch):
    built_clones = []

    async def create_instant_voice(context, *, name, clips, description=""):
        built_clones.append([clip_bytes for _name, clip_bytes, _mime in clips])
        return f"ivc-{len(built_clones)}"

    async def voice_is_blocked(context, *, voice_id):
        return False

    monkeypatch.setattr(elevenlabs_client, "create_instant_voice", create_instant_voice)
    monkeypatch.setattr(elevenlabs_client, "voice_is_blocked", voice_is_blocked)
    return built_clones


@pytest.fixture
def cut_turns(monkeypatch):
    calls = []

    async def fake_cut(audio_data_uri, turns):
        calls.append(turns)
        return CUT_CLIP_DATA_URI, sum(
            end - start for start, end in clips.target_windows(turns)
        )

    monkeypatch.setattr(clips, "cut_target_turns_to_mp3_data_uri", fake_cut)
    return calls


@pytest.fixture
def reference_audio(monkeypatch):
    from src.anubis.utils.voice import reference_audio as reference_audio_module

    state = {
        "stored": {
            "audio_data_uri": AUDIO_DATA_URI,
            "transcript_text": "Hey! Listen!",
            "filename": FILENAME,
            "namespace_filename": NAMESPACE_FILENAME,
            "duration_seconds": 1.3,
        },
        "writes": [],
    }

    async def read_reference_audio(store, user_id, assistant_id):
        return state["stored"]

    async def store_reference_audio(store, **keyword_arguments):
        state["writes"].append(keyword_arguments)

    monkeypatch.setattr(
        reference_audio_module, "read_reference_audio", read_reference_audio
    )
    monkeypatch.setattr(
        reference_audio_module, "store_reference_audio", store_reference_audio
    )
    return state


def _vocalization_turns(count, seconds_each=1.0, gap_seconds=1.0):
    return [
        {
            "start": index * (seconds_each + gap_seconds),
            "end": index * (seconds_each + gap_seconds) + seconds_each,
            "is_target": True,
        }
        for index in range(count)
    ]


def _media_file():
    return {
        "filename": FILENAME,
        "content_type": "audio/mpeg",
        "base64_encoded_str": AUDIO_DATA_URI,
        "namespace_filename": NAMESPACE_FILENAME,
    }


def test_the_silence_report_gives_the_stretches_of_sound():
    silences, total_seconds = clips.parse_silence_report(SILENCE_REPORT)
    assert total_seconds == pytest.approx(10.0)
    # The recording ends inside a silence, which ffmpeg reports without an end.
    assert silences == [(0.0, 1.5), (2.25, 4.0), (4.1, 6.0), (9.0, 10.0)]
    sounding_windows = clips.windows_between_silences(silences, total_seconds)
    assert [list(window) for window in sounding_windows] == [
        pytest.approx([1.5, 2.25]),
        pytest.approx([4.0, 4.1]),
        pytest.approx([6.0, 9.0]),
    ]


def test_a_stretch_too_short_or_too_long_is_not_a_vocalization():
    kept_windows = clips.short_vocalization_windows(
        [(1.5, 2.25), (4.0, 4.1), (6.0, 9.0), (20.0, 95.0)]
    )
    assert kept_windows == [(1.5, 2.25), (6.0, 9.0)]


def test_the_leading_turns_stay_within_the_reference_cap():
    reference_turns = clips.turns_within_seconds(_vocalization_turns(30), 9.5)
    assert len(reference_turns) == 9


@pytest.mark.parametrize(
    "diarized_seconds, vocalization_seconds, other_speaker_turn_count, expected",
    [
        (1.05, 30.0, 0, True),  # the Navi voice clips
        (0.0, 12.0, 0, True),  # the diarizer attributed nothing at all
        (1.05, 30.0, 1, False),  # another speaker was heard
        (40.0, 45.0, 0, False),  # the diarizer already attributed the speech
        (0.5, 2.0, 0, False),  # too little sound to be worth taking
    ],
)
def test_when_the_short_vocalizations_replace_the_diarized_turns(
    diarized_seconds, vocalization_seconds, other_speaker_turn_count, expected
):
    assert (
        voice_upload.short_vocalizations_replace_diarized_turns(
            diarized_seconds=diarized_seconds,
            vocalization_seconds=vocalization_seconds,
            other_speaker_turn_count=other_speaker_turn_count,
        )
        is expected
    )


def test_the_voice_section_minimum_never_exceeds_the_ordinary_minimum():
    assert voice_upload.voice_upload_instant_minimum_seconds(_context()) == 10
    assert (
        voice_upload.voice_upload_instant_minimum_seconds(
            _context(
                voice_upload_instant_voice_clone_minimum_seconds=90,
                elevenlabs_instant_voice_clone_minimum_seconds=60,
            )
        )
        == 60
    )
    assert (
        voice_upload.voice_upload_instant_minimum_seconds(
            _context(voice_upload_instant_voice_clone_minimum_seconds=None)
        )
        == 10
    )


@pytest.mark.asyncio
async def test_a_recording_of_shouts_builds_the_voice_and_lengthens_the_reference(
    monkeypatch, instant_clones, cut_turns, reference_audio
):
    async def short_vocalization_turns(audio_data_uri):
        return _vocalization_turns(30)

    monkeypatch.setattr(clips, "short_vocalization_turns", short_vocalization_turns)
    repository = InMemoryMediaAssetRepository()
    # The one-second clip the first processing of the recording stored.
    await corpus.add_voice_clip(
        repository,
        _context(),
        user_id=USER_ID,
        assistant_id=ASSISTANT_ID,
        audio_data_uri=CUT_CLIP_DATA_URI,
        duration_seconds=1.05,
        source="reference_upload",
        source_document_name=FILENAME,
    )
    store = _FakeStore(
        [
            _stored_turn(start=3.0, end=3.5, is_target=True),
            _stored_turn(start=10.0, end=10.55, is_target=True),
        ]
    )
    progress_events = []

    added_seconds = await voice_upload.collect_voice_from_indexed_item(
        store,
        _context(),
        user_id=USER_ID,
        assistant_id=ASSISTANT_ID,
        media_file=_media_file(),
        avatar_name="Navi",
        emit=progress_events.append,
        repository=repository,
    )

    assert added_seconds == pytest.approx(30.0)
    stored_clips = await repository.list_voice_clips(ASSISTANT_ID)
    # The one-second clip of the same recording was replaced, not added to.
    assert [clip["source"] for clip in stored_clips] == ["voice_upload"]
    assert await repository.total_voice_seconds(ASSISTANT_ID) == pytest.approx(30.0)
    # Thirty seconds is under the ordinary minimum of sixty and over the
    # Voice-section minimum of ten, so the instant clone is built.
    assert len(instant_clones) == 1
    assert (await repository.get_voice(ASSISTANT_ID))["instant_voice_id"] == "ivc-1"
    assert progress_events[0]["stage"] == "voice_reusing_short_vocalizations"
    # The reference clip grows from 1.3 s to the leading vocalizations under the cap.
    assert len(reference_audio["writes"]) == 1
    reference_write = reference_audio["writes"][0]
    assert reference_write["replace"] is True
    assert reference_write["duration_seconds"] == pytest.approx(10.0)
    assert reference_write["transcript_text"] == "Hey! Listen!"
    assert reference_write["namespace_filename"] == NAMESPACE_FILENAME


@pytest.mark.asyncio
async def test_a_recording_with_another_speaker_keeps_the_diarized_turns(
    monkeypatch, instant_clones, cut_turns, reference_audio
):
    async def short_vocalization_turns(audio_data_uri):
        return _vocalization_turns(30)

    monkeypatch.setattr(clips, "short_vocalization_turns", short_vocalization_turns)
    repository = InMemoryMediaAssetRepository()
    store = _FakeStore(
        [
            _stored_turn(start=3.0, end=5.0, is_target=True),
            _stored_turn(start=6.0, end=30.0, speaker="A"),
        ]
    )

    added_seconds = await voice_upload.collect_voice_from_indexed_item(
        store,
        _context(),
        user_id=USER_ID,
        assistant_id=ASSISTANT_ID,
        media_file=_media_file(),
        avatar_name="Navi",
        repository=repository,
    )

    assert added_seconds == pytest.approx(2.0)
    assert reference_audio["writes"] == []
    assert instant_clones == []


@pytest.mark.asyncio
async def test_a_reference_clip_from_another_recording_is_left_alone(
    monkeypatch, instant_clones, cut_turns, reference_audio
):
    async def short_vocalization_turns(audio_data_uri):
        return _vocalization_turns(30)

    monkeypatch.setattr(clips, "short_vocalization_turns", short_vocalization_turns)
    reference_audio["stored"]["namespace_filename"] = "another-recording"
    repository = InMemoryMediaAssetRepository()
    store = _FakeStore([_stored_turn(start=3.0, end=3.5, is_target=True)])

    await voice_upload.collect_voice_from_indexed_item(
        store,
        _context(),
        user_id=USER_ID,
        assistant_id=ASSISTANT_ID,
        media_file=_media_file(),
        avatar_name="Navi",
        repository=repository,
    )

    assert reference_audio["writes"] == []
