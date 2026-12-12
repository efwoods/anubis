"""A conversation corpus built from published, speaker-labelled transcripts.

The corpus is the free half of the conversation-behaviour evaluation: every
episode is a published transcript (no audio, no diarizer, no model call) turned
into role-converted turns, where the avatar's person speaks as ``assistant``
and every other speaker speaks as ``user``.

Episodes are split whole, by age: the oldest episodes are the ``train`` split
(the episodes an avatar under test may ingest), the middle episodes are the
``development`` split (the episodes a prompt change is tuned against), and the
newest episodes are the ``test`` split (scored once, and newest so the test
split also shows drift of the person over time). No episode is in two splits.

A replay context names one position in one episode: the real turns before the
position are the conversation so far, and the avatar's person's real turn at
the position is the turn a generated turn is compared with.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Sequence

from src.anubis.utils.speech.published_transcripts import speaker_name_matches_avatar

TRAIN_SPLIT = "train"
DEVELOPMENT_SPLIT = "development"
TEST_SPLIT = "test"
SPLIT_NAMES = (TRAIN_SPLIT, DEVELOPMENT_SPLIT, TEST_SPLIT)

DIALOGUE_KIND = "dialogue"
MONOLOGUE_KIND = "monologue"

OPENING_POSITION = "opening"
MIDDLE_POSITION = "middle"
CLOSING_POSITION = "closing"

# An episode where the avatar's person speaks at least this share of the words
# has no conversation partner to react to, so the episode is a monologue.
_MONOLOGUE_MINIMUM_AVATAR_WORD_SHARE = 0.95
# The first and the last tenth of the turns of an episode hold the opening and
# closing rituals (introduction, thanks, sign-off), which behave differently
# from the body of the conversation and are sampled separately.
_EDGE_POSITION_SHARE = 0.10
_POSITION_SAMPLE_SHARES = {
    OPENING_POSITION: 0.15,
    MIDDLE_POSITION: 0.70,
    CLOSING_POSITION: 0.15,
}


@dataclass
class ConversationTurn:
    """One merged turn: every consecutive segment of one role, joined."""

    role: str
    speaker: str
    text: str
    start_seconds: float | None = None


@dataclass
class ConversationEpisode:
    """One published episode as role-converted turns."""

    episode_id: str
    title: str
    guest_name: str
    transcript_url: str
    listing_position: int | None
    kind: str
    turns: List[ConversationTurn] = field(default_factory=list)

    @property
    def source_url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.episode_id}"


@dataclass(frozen=True)
class ReplayContext:
    """One position in one episode where the avatar's person really spoke.

    ``turn_index`` is the index of the real ``assistant`` turn in the turns of
    the episode; the turns before ``turn_index`` are the conversation so far.
    """

    episode_id: str
    turn_index: int
    position: str

    @property
    def context_id(self) -> str:
        return f"{self.episode_id}:{self.turn_index}"


def word_count(text: str) -> int:
    return len((text or "").split())


def role_converted_turns(
    segments: Sequence[Dict[str, Any]],
    *,
    avatar_name: str,
    avatar_speaker_aliases: Sequence[str] = (),
) -> List[ConversationTurn]:
    """Merge speaker-labelled segments into role-converted turns.

    The merge rule is the rule of ``_build_adapter_dialogue_document`` in the
    upload pipeline: a segment of the avatar's person is ``assistant``, every
    other segment is ``user``, and consecutive segments of one role become one
    turn joined by a line break. A ``user`` turn keeps the name of the first
    speaker of the turn.

    ``avatar_speaker_aliases`` are further speaker labels of the avatar's
    person, matched whole and without regard to case: one published transcript
    labels the host "Lex", and a first name alone is never matched by the
    general rule, because a guest may share the first name.
    """
    alias_labels = {alias.strip().casefold() for alias in avatar_speaker_aliases if alias.strip()}
    turns: List[ConversationTurn] = []
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        speaker = str(segment.get("speaker") or "").strip()
        is_avatar_speaker = speaker.casefold() in alias_labels or speaker_name_matches_avatar(
            speaker, avatar_name
        )
        role = "assistant" if is_avatar_speaker else "user"
        if turns and turns[-1].role == role:
            turns[-1].text = turns[-1].text + "\n" + text
            continue
        start = segment.get("start")
        turns.append(
            ConversationTurn(
                role=role,
                speaker=speaker,
                text=text,
                start_seconds=float(start) if start is not None else None,
            )
        )
    return turns


def episode_kind(turns: Sequence[ConversationTurn]) -> str:
    """Whether the turns are a dialogue or a monologue of the avatar's person."""
    avatar_words = sum(word_count(turn.text) for turn in turns if turn.role == "assistant")
    all_words = sum(word_count(turn.text) for turn in turns)
    if all_words == 0:
        return MONOLOGUE_KIND
    if avatar_words / all_words >= _MONOLOGUE_MINIMUM_AVATAR_WORD_SHARE:
        return MONOLOGUE_KIND
    return DIALOGUE_KIND


def build_conversation_episode(
    segments: Sequence[Dict[str, Any]],
    *,
    avatar_name: str,
    episode_id: str,
    title: str,
    guest_name: str,
    transcript_url: str,
    listing_position: int | None,
    avatar_speaker_aliases: Sequence[str] = (),
) -> ConversationEpisode | None:
    """Build one episode; ``None`` when the avatar's person never speaks."""
    turns = role_converted_turns(
        segments, avatar_name=avatar_name, avatar_speaker_aliases=avatar_speaker_aliases
    )
    if not any(turn.role == "assistant" for turn in turns):
        return None
    return ConversationEpisode(
        episode_id=episode_id,
        title=title,
        guest_name=guest_name,
        transcript_url=transcript_url,
        listing_position=listing_position,
        kind=episode_kind(turns),
        turns=turns,
    )


def assign_episode_splits(
    episodes: Sequence[ConversationEpisode],
    *,
    development_share: float = 0.15,
    test_share: float = 0.15,
) -> Dict[str, List[str]]:
    """Assign every episode to exactly one split, by age.

    ``listing_position`` 0 is the newest episode. The newest dialogues are the
    ``test`` split, the next newest dialogues are the ``development`` split and
    the remaining dialogues are the ``train`` split. A monologue has no
    next-turn choice to score, and an episode with no ``listing_position`` has
    no known age, so both always join the ``train`` split.
    """
    if development_share < 0 or test_share < 0 or development_share + test_share >= 1:
        raise ValueError("development_share and test_share must be shares below 1 in total")
    splits: Dict[str, List[str]] = {name: [] for name in SPLIT_NAMES}
    dated_dialogues = sorted(
        (
            episode
            for episode in episodes
            if episode.kind == DIALOGUE_KIND and episode.listing_position is not None
        ),
        key=lambda episode: episode.listing_position or 0,
    )
    dated_dialogue_ids = {episode.episode_id for episode in dated_dialogues}
    test_count = int(round(len(dated_dialogues) * test_share))
    development_count = int(round(len(dated_dialogues) * development_share))
    for index, episode in enumerate(dated_dialogues):
        if index < test_count:
            splits[TEST_SPLIT].append(episode.episode_id)
        elif index < test_count + development_count:
            splits[DEVELOPMENT_SPLIT].append(episode.episode_id)
        else:
            splits[TRAIN_SPLIT].append(episode.episode_id)
    for episode in episodes:
        if episode.episode_id not in dated_dialogue_ids:
            splits[TRAIN_SPLIT].append(episode.episode_id)
    return splits


def turn_position(turn_index: int, turn_count: int) -> str:
    """Name the part of the episode a turn index falls in."""
    if turn_count <= 0:
        return MIDDLE_POSITION
    share = turn_index / turn_count
    if share < _EDGE_POSITION_SHARE:
        return OPENING_POSITION
    if share >= 1 - _EDGE_POSITION_SHARE:
        return CLOSING_POSITION
    return MIDDLE_POSITION


def candidate_replay_contexts(
    episode: ConversationEpisode, *, minimum_guest_turn_words: int = 3
) -> List[ReplayContext]:
    """Every position of an episode where the avatar's person answers a guest.

    A position qualifies when the turn is an ``assistant`` turn and the turn
    before the position is a ``user`` turn of at least
    ``minimum_guest_turn_words`` words, so the generated turn always has a
    real turn of a conversation partner to react to.
    """
    contexts: List[ReplayContext] = []
    turn_count = len(episode.turns)
    for turn_index in range(1, turn_count):
        turn = episode.turns[turn_index]
        previous_turn = episode.turns[turn_index - 1]
        if turn.role != "assistant" or previous_turn.role != "user":
            continue
        if word_count(previous_turn.text) < minimum_guest_turn_words:
            continue
        contexts.append(
            ReplayContext(
                episode_id=episode.episode_id,
                turn_index=turn_index,
                position=turn_position(turn_index, turn_count),
            )
        )
    return contexts


def sample_replay_contexts(
    episodes: Sequence[ConversationEpisode],
    *,
    count: int,
    seed: int = 0,
    minimum_guest_turn_words: int = 3,
) -> List[ReplayContext]:
    """Sample ``count`` replay contexts, the same contexts for the same seed.

    The sample is stratified by position (opening, middle, closing) and drawn
    round-robin across episodes, so no single long episode dominates the
    sample. The returned order is stable: a smaller ``count`` with the same
    seed returns a prefix-compatible subset drawn the same way, which keeps a
    cheap pilot run comparable with a later wider run.
    """
    if count <= 0:
        return []
    randomizer = random.Random(seed)
    by_position: Dict[str, Dict[str, List[ReplayContext]]] = {
        position: {} for position in _POSITION_SAMPLE_SHARES
    }
    for episode in sorted(episodes, key=lambda candidate: candidate.episode_id):
        if episode.kind != DIALOGUE_KIND:
            continue
        for context in candidate_replay_contexts(
            episode, minimum_guest_turn_words=minimum_guest_turn_words
        ):
            by_position[context.position].setdefault(episode.episode_id, []).append(context)

    ordered_by_position: Dict[str, List[ReplayContext]] = {}
    for position, contexts_by_episode in by_position.items():
        queues = []
        for episode_id in sorted(contexts_by_episode):
            queue = list(contexts_by_episode[episode_id])
            randomizer.shuffle(queue)
            queues.append(queue)
        randomizer.shuffle(queues)
        ordered: List[ReplayContext] = []
        while any(queues):
            for queue in queues:
                if queue:
                    ordered.append(queue.pop())
        ordered_by_position[position] = ordered

    targets = {
        position: int(round(count * share))
        for position, share in _POSITION_SAMPLE_SHARES.items()
    }
    targets[MIDDLE_POSITION] += count - sum(targets.values())
    sampled: List[ReplayContext] = []
    leftovers: List[ReplayContext] = []
    for position in _POSITION_SAMPLE_SHARES:
        ordered = ordered_by_position[position]
        sampled.extend(ordered[: targets[position]])
        leftovers.extend(ordered[targets[position] :])
    if len(sampled) < count:
        sampled.extend(leftovers[: count - len(sampled)])
    return sampled[:count]


def episode_to_record(episode: ConversationEpisode) -> Dict[str, Any]:
    return asdict(episode)


def episode_from_record(record: Dict[str, Any]) -> ConversationEpisode:
    return ConversationEpisode(
        episode_id=record["episode_id"],
        title=record.get("title") or "",
        guest_name=record.get("guest_name") or "",
        transcript_url=record.get("transcript_url") or "",
        listing_position=record.get("listing_position"),
        kind=record.get("kind") or DIALOGUE_KIND,
        turns=[ConversationTurn(**turn) for turn in record.get("turns") or []],
    )


def write_conversation_corpus(
    corpus_directory: str,
    episodes: Sequence[ConversationEpisode],
    splits: Dict[str, List[str]],
    *,
    avatar_name: str,
    avatar_speaker_aliases: Sequence[str] = (),
) -> None:
    """Write one file per episode and the split manifest."""
    episodes_directory = os.path.join(corpus_directory, "episodes")
    os.makedirs(episodes_directory, exist_ok=True)
    for episode in episodes:
        with open(
            os.path.join(episodes_directory, f"{episode.episode_id}.json"), "w", encoding="utf-8"
        ) as episode_file:
            json.dump(episode_to_record(episode), episode_file, ensure_ascii=False, indent=1)
    manifest = {
        "avatar_name": avatar_name,
        "avatar_speaker_aliases": list(avatar_speaker_aliases),
        "episode_count": len(episodes),
        "splits": splits,
        "episodes": [
            {
                "episode_id": episode.episode_id,
                "title": episode.title,
                "guest_name": episode.guest_name,
                "kind": episode.kind,
                "listing_position": episode.listing_position,
                "turn_count": len(episode.turns),
                "avatar_turn_count": sum(
                    1 for turn in episode.turns if turn.role == "assistant"
                ),
                "word_count": sum(word_count(turn.text) for turn in episode.turns),
            }
            for episode in episodes
        ],
    }
    with open(
        os.path.join(corpus_directory, "split_manifest.json"), "w", encoding="utf-8"
    ) as manifest_file:
        json.dump(manifest, manifest_file, ensure_ascii=False, indent=1)


def read_split_manifest(corpus_directory: str) -> Dict[str, Any]:
    with open(
        os.path.join(corpus_directory, "split_manifest.json"), encoding="utf-8"
    ) as manifest_file:
        manifest: Dict[str, Any] = json.load(manifest_file)
    return manifest


def read_conversation_episodes(
    corpus_directory: str, *, split: str | None = None
) -> List[ConversationEpisode]:
    """Read the episodes of one split, or every episode when ``split`` is ``None``."""
    manifest = read_split_manifest(corpus_directory)
    if split is None:
        episode_ids: Iterable[str] = [
            episode_id for name in SPLIT_NAMES for episode_id in manifest["splits"].get(name, [])
        ]
    else:
        if split not in SPLIT_NAMES:
            raise ValueError(f"Unknown split {split!r}; expected one of {SPLIT_NAMES}")
        episode_ids = manifest["splits"].get(split, [])
    episodes: List[ConversationEpisode] = []
    for episode_id in episode_ids:
        with open(
            os.path.join(corpus_directory, "episodes", f"{episode_id}.json"), encoding="utf-8"
        ) as episode_file:
            episodes.append(episode_from_record(json.load(episode_file)))
    return episodes


def episodes_named_in_sources(
    episodes: Sequence[ConversationEpisode], stored_sources: Iterable[str]
) -> List[str]:
    """Return the ids of the episodes a list of stored source strings names.

    The evaluation refuses to score an episode the avatar under test has
    already ingested: a replayed turn of an ingested episode can be answered
    by retrieving the real turn, which measures memory and not behaviour.
    """
    joined_sources = "\n".join(str(source or "") for source in stored_sources)
    return [episode.episode_id for episode in episodes if episode.episode_id in joined_sources]
