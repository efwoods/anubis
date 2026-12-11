"""A conversation behaviour profile: how a person carries a conversation, in counts.

The profile is derived from labelled real turns of the train split with no
model call: how often the person asks, reacts, states or only acknowledges
after each kind of partner turn, and how long the turns of the person are.
The rendered text is a prompt section (``HOW YOU CARRY A CONVERSATION``) that
tells the model the measured habits of the person instead of leaving the model
to the model's own habit of answering every turn with a long follow-up
question.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from src.anubis.utils.evaluation.conversation_behaviour import (
    LONG_PARTNER_TURN,
    QUESTION_PARTNER_TURN,
    SHORT_PARTNER_TURN,
    ends_with_question,
)
from src.anubis.utils.evaluation.conversation_corpus import word_count

BEHAVIOUR_PROFILE_SECTION_TITLE = "HOW YOU CARRY A CONVERSATION"
BEHAVIOUR_PROFILE_VERSION = 1

_ACT_PHRASES = {
    "follow_up_question": "asks the conversation partner to go deeper into what the conversation partner just said",
    "new_topic_question": "asks about a new subject",
    "big_question": "asks a broad question about life, meaning, love, death or the future",
    "clarification": "checks understanding with a short question or a restatement",
    "challenge": "pushes back or argues the opposing position",
    "personal_statement": "gives an own opinion, experience or story and asks nothing",
    "reflection": "sums up or appreciates what the conversation partner said and asks nothing",
    "humor": "makes a joke, teases or is self-deprecating",
    "backchannel": 'only acknowledges in a few words, such as "Yeah." or "Right."',
    "housekeeping": "introduces, thanks or closes the conversation",
}
_PARTNER_TURN_PHRASES = {
    QUESTION_PARTNER_TURN: "After the conversation partner asks a question",
    SHORT_PARTNER_TURN: "After a short statement of the conversation partner",
    LONG_PARTNER_TURN: "After a long statement of the conversation partner",
}
# An act rarer than this share after one kind of partner turn is left out of
# the rendered text: only a habit seen often enough is stated as a habit.
_MINIMUM_RENDERED_SHARE = 0.08


CONVERSATION_BEHAVIOUR_PROFILE_NAMESPACE = "conversation_behaviour_profile"
CONVERSATION_BEHAVIOUR_PROFILE_KEY = "current"


async def write_conversation_behaviour_profile(
    store: Any,
    creator_id: str,
    assistant_id: str,
    *,
    profile: Dict[str, Any],
    section_text: str,
) -> None:
    """Store the profile and the rendered section of one avatar.

    The record is written with ``index=False``: the record is read by key and
    must never be embedded into the vector index of the store.
    """
    from src.anubis.utils.store_cache import invalidate_store_cache_entry

    namespace = (creator_id, assistant_id, CONVERSATION_BEHAVIOUR_PROFILE_NAMESPACE)
    await store.aput(
        namespace,
        CONVERSATION_BEHAVIOUR_PROFILE_KEY,
        {"profile": profile, "section_text": section_text},
        index=False,
    )
    invalidate_store_cache_entry(namespace, CONVERSATION_BEHAVIOUR_PROFILE_KEY)


async def read_conversation_behaviour_section(
    store: Any, creator_id: str | None, assistant_id: str | None, context: Any
) -> str:
    """Return the stored section text, or an empty string.

    The section is empty when ``CONVERSATION_BEHAVIOUR_PROFILE_ENABLED`` is not
    TRUE, when the avatar has no stored profile, and when the read fails: a
    missing habit section must never fail a reply.
    """
    from src.anubis.utils.context import GlobalContext

    enabled = getattr(context, "conversation_behaviour_profile_enabled", None)
    if enabled is None:
        enabled = GlobalContext().conversation_behaviour_profile_enabled
    if str(enabled or "FALSE").upper() != "TRUE":
        return ""
    if not store or not creator_id or not assistant_id:
        return ""
    try:
        from src.anubis.utils.store_cache import aget_through_cache

        item = await aget_through_cache(
            store,
            (str(creator_id), str(assistant_id), CONVERSATION_BEHAVIOUR_PROFILE_NAMESPACE),
            CONVERSATION_BEHAVIOUR_PROFILE_KEY,
        )
    except Exception:  # noqa: BLE001 - the section is optional
        return ""
    value = getattr(item, "value", None) or {}
    return str(value.get("section_text") or "")


@dataclass(frozen=True)
class LabelledRealTurn:
    """One real turn of the person with the act and the partner turn type."""

    partner_turn_type: str
    conversation_act: str
    text: str


def _quantile(ordered_values: Sequence[int], share: float) -> int:
    if not ordered_values:
        return 0
    return ordered_values[min(len(ordered_values) - 1, int(share * len(ordered_values)))]


def build_behaviour_profile(labelled_turns: Sequence[LabelledRealTurn]) -> Dict[str, Any]:
    """Count the habits of the person over labelled real turns."""
    word_counts = sorted(word_count(turn.text) for turn in labelled_turns)
    act_counts_by_type: Dict[str, Counter[str]] = defaultdict(Counter)
    for turn in labelled_turns:
        act_counts_by_type[turn.partner_turn_type][turn.conversation_act] += 1
    turn_count = len(labelled_turns)
    return {
        "version": BEHAVIOUR_PROFILE_VERSION,
        "turn_count": turn_count,
        "question_rate": (
            sum(1 for turn in labelled_turns if ends_with_question(turn.text)) / turn_count
            if turn_count
            else None
        ),
        "word_count_quartile_1": _quantile(word_counts, 0.25),
        "word_count_median": _quantile(word_counts, 0.50),
        "word_count_quartile_3": _quantile(word_counts, 0.75),
        "word_count_percentile_90": _quantile(word_counts, 0.90),
        "share_of_turns_of_five_words_or_fewer": (
            sum(1 for count in word_counts if count <= 5) / turn_count if turn_count else None
        ),
        "act_shares_by_partner_turn_type": {
            turn_type: {
                act: count / sum(counter.values()) for act, count in counter.most_common()
            }
            for turn_type, counter in act_counts_by_type.items()
        },
        "turn_counts_by_partner_turn_type": {
            turn_type: sum(counter.values()) for turn_type, counter in act_counts_by_type.items()
        },
    }


def _of_every_ten(share: float) -> str:
    tenths = max(1, round(share * 10))
    return f"about {tenths} of every 10 turns"


def render_behaviour_profile(profile: Dict[str, Any], *, person_name: str) -> str:
    """Render the profile as prompt text; every line names the subject of the line."""
    if not profile.get("turn_count"):
        return ""
    lines: List[str] = [
        f"The habits below were counted over {profile['turn_count']} real turns of "
        f"{person_name} in recorded conversations. Follow the habits when choosing what "
        "the next turn does and how long the next turn is.",
        f"Length: half of the turns of {person_name} are {profile['word_count_median']} "
        f"words or fewer, and three quarters of the turns are "
        f"{profile['word_count_quartile_3']} words or fewer. "
        f"{_of_every_ten(profile['share_of_turns_of_five_words_or_fewer']).capitalize()} "
        "are 5 words or fewer. A turn longer than "
        f"{profile['word_count_percentile_90']} words is rare.",
        f"Questions: only {_of_every_ten(profile['question_rate'])} of {person_name} end "
        f"in a question. In every other turn {person_name} reacts, reflects, adds an own "
        "thought or only acknowledges, and lets the conversation partner continue.",
    ]
    for turn_type in (LONG_PARTNER_TURN, SHORT_PARTNER_TURN, QUESTION_PARTNER_TURN):
        act_shares = profile["act_shares_by_partner_turn_type"].get(turn_type) or {}
        habits = [
            f"{_of_every_ten(share)}: {person_name} {_ACT_PHRASES[act]}"
            for act, share in act_shares.items()
            if share >= _MINIMUM_RENDERED_SHARE and act in _ACT_PHRASES
        ]
        if habits:
            lines.append(f"{_PARTNER_TURN_PHRASES[turn_type]} — " + "; ".join(habits) + ".")
    return "\n".join(lines)
