"""Measuring what a person does next in a conversation.

Linguistic structure (how a turn is worded) is measured by the style features
in ``src/anubis/utils/dataset/style_features.py``. This module measures the
behavioural choice: given the conversation so far, WHAT the person does with
the next turn. A generated turn and the real turn at the same position are
each reduced to:

- free numbers: the word count, whether the turn ends in a question, and the
  kind of partner turn the turn answers;
- one conversation act from a fixed list, assigned by a classification model
  that never learns which turn is real and which turn is generated.

The metrics compare the two reductions position by position (act agreement,
length error) and as distributions (Jensen-Shannon divergence of the acts,
question rate). Two prompt variants are compared on the SAME positions with a
paired bootstrap, so a difference counts only when the confidence interval of
the difference excludes zero.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Literal, Sequence, Tuple

from pydantic import BaseModel, Field

from src.anubis.utils.evaluation.conversation_corpus import word_count

CONVERSATION_ACT_PROMPT_VERSION = 1

CONVERSATION_ACTS: Tuple[str, ...] = (
    "follow_up_question",
    "new_topic_question",
    "big_question",
    "clarification",
    "challenge",
    "personal_statement",
    "reflection",
    "humor",
    "backchannel",
    "housekeeping",
)

ConversationActName = Literal[
    "follow_up_question",
    "new_topic_question",
    "big_question",
    "clarification",
    "challenge",
    "personal_statement",
    "reflection",
    "humor",
    "backchannel",
    "housekeeping",
]

CONVERSATION_ACT_SYSTEM_PROMPT = """\
<ROLE>
You label turns of a recorded conversation between a HOST and a PARTNER.
</ROLE>

<TASK>
Each ITEM holds the end of one PARTNER_TURN and the HOST_TURN that follows the PARTNER_TURN. For every ITEM, choose the one conversation act that best names what the HOST_TURN does. When a HOST_TURN does several things, choose the act the HOST_TURN ends on, because the end of the HOST_TURN is what the PARTNER answers next.
</TASK>

<CONVERSATION_ACTS>
follow_up_question: the HOST_TURN asks the PARTNER to go deeper into the subject of the PARTNER_TURN.
new_topic_question: the HOST_TURN asks about a subject the PARTNER_TURN did not raise.
big_question: the HOST_TURN asks a broad question about life, meaning, love, death, fear, advice or the far future.
clarification: the HOST_TURN checks understanding, by asking what the PARTNER meant or by restating the PARTNER_TURN as a question.
challenge: the HOST_TURN disagrees with the PARTNER_TURN, pushes back, or argues the opposing position.
personal_statement: the HOST_TURN gives the opinion, experience or story of the HOST and asks nothing.
reflection: the HOST_TURN summarizes, rephrases or appreciates the PARTNER_TURN and asks nothing.
humor: the HOST_TURN is mainly a joke, a tease, sarcasm or self-deprecation.
backchannel: the HOST_TURN is a short acknowledgement that adds no content, such as "Yeah." or "Right."
housekeeping: the HOST_TURN introduces the PARTNER, thanks the PARTNER, ends the conversation, or handles logistics.
</CONVERSATION_ACTS>

<OUTPUT>
Return one label for every ITEM, with the item_number of the ITEM. Use only the names in CONVERSATION_ACTS.
</OUTPUT>
"""

QUESTION_PARTNER_TURN = "question"
SHORT_PARTNER_TURN = "short_statement"
LONG_PARTNER_TURN = "long_statement"
_LONG_PARTNER_TURN_MINIMUM_WORDS = 120

_PARTNER_EXCERPT_CHARACTERS = 500
_HOST_TURN_CHARACTERS = 1500


class ConversationActLabel(BaseModel):
    """The conversation act of one ITEM."""

    item_number: int = Field(description="The number attribute of the ITEM.")
    conversation_act: ConversationActName


class ConversationActBatch(BaseModel):
    """One label for every ITEM of the request."""

    labels: List[ConversationActLabel]


@dataclass(frozen=True)
class ActLabellingItem:
    """One host turn to label, with the end of the partner turn before the host turn."""

    partner_excerpt: str
    host_turn: str

    def key_payload(self, *, model_name: str) -> Dict[str, Any]:
        return {
            "model": model_name,
            "prompt_version": CONVERSATION_ACT_PROMPT_VERSION,
            "partner_excerpt": self.partner_excerpt,
            "host_turn": self.host_turn,
        }


def act_labelling_item(partner_turn: str, host_turn: str) -> ActLabellingItem:
    """Build the labelling item of one host turn.

    Only the end of the partner turn is kept (the end is what the host reacts
    to) and a long host turn is cut to the beginning and the end, which bounds
    the price of labelling a turn of any length.
    """
    partner_excerpt = (partner_turn or "").strip()[-_PARTNER_EXCERPT_CHARACTERS:]
    host_text = (host_turn or "").strip()
    if len(host_text) > _HOST_TURN_CHARACTERS:
        half = _HOST_TURN_CHARACTERS // 2
        host_text = host_text[:half] + " [...] " + host_text[-half:]
    return ActLabellingItem(partner_excerpt=partner_excerpt, host_turn=host_text)


def act_labelling_human_message(items: Sequence[ActLabellingItem]) -> str:
    blocks = []
    for item_number, item in enumerate(items, start=1):
        blocks.append(
            f'<ITEM number="{item_number}">\n'
            f"<PARTNER_TURN>{item.partner_excerpt}</PARTNER_TURN>\n"
            f"<HOST_TURN>{item.host_turn}</HOST_TURN>\n"
            "</ITEM>"
        )
    return "\n\n".join(blocks)


def labels_by_item_number(batch: ConversationActBatch, item_count: int) -> List[str | None]:
    """Return the label of each item in item order; ``None`` for an unlabelled item."""
    labels: List[str | None] = [None] * item_count
    for label in batch.labels:
        if 1 <= label.item_number <= item_count:
            labels[label.item_number - 1] = label.conversation_act
    return labels


# ---------------------------------------------------------------------------
# Free features
# ---------------------------------------------------------------------------


def ends_with_question(text: str) -> bool:
    """Whether the last sentence of a turn is a question."""
    stripped = (text or "").strip().rstrip("\"'”’)] ")
    return stripped.endswith("?")


def partner_turn_type(partner_turn: str) -> str:
    """Name the kind of partner turn a host turn answers, with no model call."""
    if ends_with_question(partner_turn):
        return QUESTION_PARTNER_TURN
    if word_count(partner_turn) >= _LONG_PARTNER_TURN_MINIMUM_WORDS:
        return LONG_PARTNER_TURN
    return SHORT_PARTNER_TURN


def length_log_ratio(generated_text: str, real_text: str) -> float:
    """Natural logarithm of generated words over real words (0.0 is equal length)."""
    return math.log((word_count(generated_text) + 1) / (word_count(real_text) + 1))


# ---------------------------------------------------------------------------
# Scored turns and metrics
# ---------------------------------------------------------------------------


@dataclass
class ScoredTurn:
    """One generated turn beside the real turn at the same position."""

    context_id: str
    sample_index: int
    position: str
    partner_turn_type: str
    real_text: str
    generated_text: str
    real_act: str | None
    generated_act: str | None

    @property
    def act_match(self) -> float | None:
        if self.real_act is None or self.generated_act is None:
            return None
        return 1.0 if self.real_act == self.generated_act else 0.0

    @property
    def absolute_length_log_ratio(self) -> float:
        return abs(length_log_ratio(self.generated_text, self.real_text))

    @property
    def question_match(self) -> float:
        return (
            1.0
            if ends_with_question(self.generated_text) == ends_with_question(self.real_text)
            else 0.0
        )


def _distribution(labels: Iterable[str]) -> Dict[str, float]:
    counts = Counter(labels)
    total = sum(counts.values())
    if not total:
        return {}
    return {label: count / total for label, count in counts.items()}


def jensen_shannon_divergence(
    first: Dict[str, float], second: Dict[str, float]
) -> float | None:
    """Jensen-Shannon divergence in bits: 0.0 for equal distributions, 1.0 at most."""
    if not first or not second:
        return None
    divergence = 0.0
    for label in set(first) | set(second):
        first_share = first.get(label, 0.0)
        second_share = second.get(label, 0.0)
        middle_share = (first_share + second_share) / 2
        if first_share:
            divergence += 0.5 * first_share * math.log2(first_share / middle_share)
        if second_share:
            divergence += 0.5 * second_share * math.log2(second_share / middle_share)
    return max(0.0, divergence)


def conditional_act_divergence(scored_turns: Sequence[ScoredTurn]) -> float | None:
    """Act divergence within each partner turn type, weighted by turn count.

    Comparing the act distributions within one partner turn type asks whether
    the generated turns react to a question, a short statement and a long
    statement the way the real turns do, which a single distribution over all
    turns can hide.
    """
    by_type: Dict[str, List[ScoredTurn]] = defaultdict(list)
    for scored_turn in scored_turns:
        if scored_turn.real_act is not None and scored_turn.generated_act is not None:
            by_type[scored_turn.partner_turn_type].append(scored_turn)
    weighted_sum = 0.0
    weight = 0
    for turns_of_type in by_type.values():
        divergence = jensen_shannon_divergence(
            _distribution(str(turn.real_act) for turn in turns_of_type),
            _distribution(str(turn.generated_act) for turn in turns_of_type),
        )
        if divergence is None:
            continue
        weighted_sum += divergence * len(turns_of_type)
        weight += len(turns_of_type)
    return weighted_sum / weight if weight else None


def confusion_matrix(scored_turns: Sequence[ScoredTurn]) -> Dict[str, Dict[str, int]]:
    """Counts of generated acts for each real act (real act → generated act → count)."""
    matrix: Dict[str, Dict[str, int]] = {}
    for scored_turn in scored_turns:
        if scored_turn.real_act is None or scored_turn.generated_act is None:
            continue
        row = matrix.setdefault(scored_turn.real_act, {})
        row[scored_turn.generated_act] = row.get(scored_turn.generated_act, 0) + 1
    return matrix


def most_frequent_act_by_partner_turn_type(
    labelled_real_turns: Iterable[Tuple[str, str]],
) -> Dict[str, str]:
    """The most frequent real act after each partner turn type.

    ``labelled_real_turns`` holds ``(partner turn type, real act)`` pairs of
    the train split. Always answering with the most frequent act is the floor
    a generated turn has to beat: a model that scores below the floor knows
    less about the person than one line of counting does.
    """
    counts: Dict[str, Counter[str]] = defaultdict(Counter)
    for turn_type, act in labelled_real_turns:
        counts[turn_type][act] += 1
    return {turn_type: counter.most_common(1)[0][0] for turn_type, counter in counts.items()}


def floor_act_agreement(
    scored_turns: Sequence[ScoredTurn], most_frequent_act: Dict[str, str]
) -> float | None:
    """Act agreement of always answering with the most frequent train act."""
    matches = [
        1.0 if most_frequent_act.get(turn.partner_turn_type) == turn.real_act else 0.0
        for turn in scored_turns
        if turn.real_act is not None and turn.sample_index == 0
    ]
    return sum(matches) / len(matches) if matches else None


def _mean(values: Iterable[float | None]) -> float | None:
    kept = [value for value in values if value is not None]
    return sum(kept) / len(kept) if kept else None


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def sample_consistency(scored_turns: Sequence[ScoredTurn]) -> Dict[str, Any]:
    """How much the act varies between samples of one position.

    ``modal_act_share`` is the mean share of the samples of a position that
    chose the most common act of the position: 1.0 means every sample of every
    position made the same choice. ``any_sample_match`` is the share of
    positions where at least one sample matched the real act, which is the
    ceiling re-sampling alone could reach.
    """
    by_context: Dict[str, List[ScoredTurn]] = defaultdict(list)
    for scored_turn in scored_turns:
        if scored_turn.generated_act is not None:
            by_context[scored_turn.context_id].append(scored_turn)
    repeated = {
        context_id: turns for context_id, turns in by_context.items() if len(turns) > 1
    }
    if not repeated:
        return {"positions_with_several_samples": 0}
    modal_shares = []
    any_matches = []
    length_spreads = []
    for turns in repeated.values():
        act_counts = Counter(str(turn.generated_act) for turn in turns)
        modal_shares.append(act_counts.most_common(1)[0][1] / len(turns))
        any_matches.append(1.0 if any(turn.act_match == 1.0 for turn in turns) else 0.0)
        word_counts = [word_count(turn.generated_text) for turn in turns]
        length_spreads.append(max(word_counts) - min(word_counts))
    return {
        "positions_with_several_samples": len(repeated),
        "modal_act_share": _mean(modal_shares),
        "any_sample_match": _mean(any_matches),
        "median_word_count_spread": _median(length_spreads),
    }


def summarize_scored_turns(scored_turns: Sequence[ScoredTurn]) -> Dict[str, Any]:
    """Aggregate the behaviour metrics of one run."""
    real_question_rate = _mean(
        1.0 if ends_with_question(turn.real_text) else 0.0 for turn in scored_turns
    )
    generated_question_rate = _mean(
        1.0 if ends_with_question(turn.generated_text) else 0.0 for turn in scored_turns
    )
    labelled = [
        turn
        for turn in scored_turns
        if turn.real_act is not None and turn.generated_act is not None
    ]
    by_position: Dict[str, Dict[str, Any]] = {}
    for position in sorted({turn.position for turn in scored_turns}):
        turns_at_position = [turn for turn in scored_turns if turn.position == position]
        by_position[position] = {
            "turn_count": len(turns_at_position),
            "act_agreement": _mean(turn.act_match for turn in turns_at_position),
            "mean_absolute_length_log_ratio": _mean(
                turn.absolute_length_log_ratio for turn in turns_at_position
            ),
        }
    return {
        "scored_turn_count": len(scored_turns),
        "position_count": len({turn.context_id for turn in scored_turns}),
        "labelled_turn_count": len(labelled),
        "act_agreement": _mean(turn.act_match for turn in scored_turns),
        "act_divergence_bits": jensen_shannon_divergence(
            _distribution(str(turn.real_act) for turn in labelled),
            _distribution(str(turn.generated_act) for turn in labelled),
        ),
        "act_divergence_within_partner_turn_type_bits": conditional_act_divergence(
            scored_turns
        ),
        "mean_absolute_length_log_ratio": _mean(
            turn.absolute_length_log_ratio for turn in scored_turns
        ),
        "median_real_word_count": _median(
            [float(word_count(turn.real_text)) for turn in scored_turns]
        ),
        "median_generated_word_count": _median(
            [float(word_count(turn.generated_text)) for turn in scored_turns]
        ),
        "real_question_rate": real_question_rate,
        "generated_question_rate": generated_question_rate,
        "question_match": _mean(turn.question_match for turn in scored_turns),
        "real_act_distribution": _distribution(str(turn.real_act) for turn in labelled),
        "generated_act_distribution": _distribution(
            str(turn.generated_act) for turn in labelled
        ),
        "confusion_matrix": confusion_matrix(scored_turns),
        "by_position": by_position,
        "sample_consistency": sample_consistency(scored_turns),
    }


# ---------------------------------------------------------------------------
# Paired comparison of two runs
# ---------------------------------------------------------------------------

PAIRED_METRICS: Tuple[str, ...] = (
    "act_match",
    "absolute_length_log_ratio",
    "question_match",
)


def per_position_metric(scored_turns: Sequence[ScoredTurn], metric: str) -> Dict[str, float]:
    """The mean of one metric over the samples of each position."""
    values: Dict[str, List[float]] = defaultdict(list)
    for scored_turn in scored_turns:
        value = getattr(scored_turn, metric)
        if value is not None:
            values[scored_turn.context_id].append(float(value))
    return {context_id: sum(kept) / len(kept) for context_id, kept in values.items()}


def paired_bootstrap_difference(
    first: Dict[str, float],
    second: Dict[str, float],
    *,
    resamples: int = 4000,
    seed: int = 0,
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """Mean of ``second - first`` over the shared positions, with a bootstrap interval.

    Both runs must have scored the same positions; only the shared positions
    are compared. ``significant`` is true when the confidence interval of the
    difference excludes zero.
    """
    shared = sorted(set(first) & set(second))
    if not shared:
        return {"shared_position_count": 0}
    differences = [second[context_id] - first[context_id] for context_id in shared]
    mean_difference = sum(differences) / len(differences)
    randomizer = random.Random(seed)
    resampled_means = []
    for _ in range(resamples):
        resample = [
            differences[randomizer.randrange(len(differences))] for _ in differences
        ]
        resampled_means.append(sum(resample) / len(resample))
    resampled_means.sort()
    tail = (1 - confidence) / 2
    low = resampled_means[int(tail * resamples)]
    high = resampled_means[min(resamples - 1, int((1 - tail) * resamples))]
    return {
        "shared_position_count": len(shared),
        "first_mean": sum(first[context_id] for context_id in shared) / len(shared),
        "second_mean": sum(second[context_id] for context_id in shared) / len(shared),
        "mean_difference": mean_difference,
        "interval_low": low,
        "interval_high": high,
        "significant": bool(low > 0 or high < 0),
    }


def compare_runs(
    first_turns: Sequence[ScoredTurn], second_turns: Sequence[ScoredTurn], *, seed: int = 0
) -> Dict[str, Dict[str, Any]]:
    """Paired comparison of two runs on every paired metric."""
    return {
        metric: paired_bootstrap_difference(
            per_position_metric(first_turns, metric),
            per_position_metric(second_turns, metric),
            seed=seed,
        )
        for metric in PAIRED_METRICS
    }


# ---------------------------------------------------------------------------
# Style distance (the existing 28-feature measure, applied to turns)
# ---------------------------------------------------------------------------


def style_distance_summary(
    generated_texts: Sequence[str],
    held_out_real_texts: Sequence[str],
    reference_real_texts: Sequence[str],
    *,
    minimum_words: int = 40,
) -> Dict[str, Any]:
    """Squared Mahalanobis distance of turns from the real turns of the train split.

    The style features are unstable on a very short text, so only turns of at
    least ``minimum_words`` words are measured. The held-out real turns are
    measured against the same reference, which gives the distance a real turn
    of the person has: a generated turn cannot be expected to sit closer.
    """
    import numpy as np

    from src.anubis.utils.dataset.style_features import (
        FEATURE_NAMES,
        compute_mahalanobis_distance,
        extract_style_features,
    )

    def feature_matrix(texts: Sequence[str]) -> Any:
        rows = [
            [float(extract_style_features(text).get(name, float("nan"))) for name in FEATURE_NAMES]
            for text in texts
            if word_count(text) >= minimum_words
        ]
        return np.array(rows, dtype=float).reshape(len(rows), len(FEATURE_NAMES))

    reference = feature_matrix(reference_real_texts)
    if reference.shape[0] < len(FEATURE_NAMES) + 2:
        return {"measured": False, "reason": "too few reference turns of the minimum length"}
    column_means = np.nanmean(reference, axis=0)
    column_means = np.where(np.isnan(column_means), 0.0, column_means)

    def filled(matrix: Any) -> Any:
        return np.where(np.isnan(matrix), column_means, matrix)

    reference = filled(reference)
    summary: Dict[str, Any] = {
        "measured": True,
        "minimum_words": minimum_words,
        "reference_turn_count": int(reference.shape[0]),
    }
    for name, texts in (("generated", generated_texts), ("held_out_real", held_out_real_texts)):
        matrix = feature_matrix(texts)
        if matrix.shape[0] == 0:
            summary[name] = {"turn_count": 0}
            continue
        distances = [
            float(distance)
            for distance in compute_mahalanobis_distance(filled(matrix), reference)
        ]
        summary[name] = {
            "turn_count": len(distances),
            "median_squared_distance": _median(distances),
            "mean_squared_distance": sum(distances) / len(distances),
        }
    return summary


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _formatted(value: Any, digits: int = 3) -> str:
    if value is None:
        return "not measured"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_behaviour_report(summary: Dict[str, Any]) -> str:
    """Render the summary of one run as Markdown."""
    metrics = summary["metrics"]
    lines = [
        f"# Conversation behaviour: {summary['avatar_name']} — variant `{summary['variant']}`",
        "",
        f"- Run: `{summary['run_label']}`; split `{summary['split']}`; model `{summary['model']}`",
        f"- Positions: {metrics['position_count']}; scored turns: {metrics['scored_turn_count']}",
        f"- Spent: ${summary['ledger']['spent_usd']:.4f} of ${summary['ledger']['budget_usd']:.2f} "
        f"({summary['ledger']['paid_call_count']} paid calls, "
        f"{summary['ledger']['cached_call_count']} answered by the cache, "
        f"${summary['ledger']['saved_by_cache_usd']:.4f} saved)",
        "",
        "## Behaviour",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Act agreement with the real turn | {_formatted(metrics['act_agreement'])} |",
        f"| Floor: most frequent train act | {_formatted(summary.get('floor_act_agreement'))} |",
        f"| Act divergence (bits, 0 is identical) | {_formatted(metrics['act_divergence_bits'])} |",
        "| Act divergence within partner turn type (bits) | "
        f"{_formatted(metrics['act_divergence_within_partner_turn_type_bits'])} |",
        "| Mean absolute log length ratio (0 is equal length) | "
        f"{_formatted(metrics['mean_absolute_length_log_ratio'])} |",
        f"| Median words, real turn | {_formatted(metrics['median_real_word_count'], 1)} |",
        "| Median words, generated turn | "
        f"{_formatted(metrics['median_generated_word_count'], 1)} |",
        f"| Question rate, real | {_formatted(metrics['real_question_rate'])} |",
        f"| Question rate, generated | {_formatted(metrics['generated_question_rate'])} |",
        "",
        "## Acts: real against generated",
        "",
        "| Act | Real share | Generated share |",
        "| --- | --- | --- |",
    ]
    for act in CONVERSATION_ACTS:
        lines.append(
            f"| {act} | {_formatted(metrics['real_act_distribution'].get(act, 0.0))} | "
            f"{_formatted(metrics['generated_act_distribution'].get(act, 0.0))} |"
        )
    lines += ["", "## Largest confusions (real act → generated act)", ""]
    confusions = [
        (count, real_act, generated_act)
        for real_act, row in metrics["confusion_matrix"].items()
        for generated_act, count in row.items()
        if real_act != generated_act
    ]
    for count, real_act, generated_act in sorted(confusions, reverse=True)[:10]:
        lines.append(f"- {count} × real `{real_act}` → generated `{generated_act}`")
    if not confusions:
        lines.append("- none")
    lines += ["", "## By position", "", "| Position | Turns | Act agreement | Length error |",
              "| --- | --- | --- | --- |"]
    for position, position_metrics in metrics["by_position"].items():
        lines.append(
            f"| {position} | {position_metrics['turn_count']} | "
            f"{_formatted(position_metrics['act_agreement'])} | "
            f"{_formatted(position_metrics['mean_absolute_length_log_ratio'])} |"
        )
    consistency = metrics["sample_consistency"]
    if consistency.get("positions_with_several_samples"):
        lines += [
            "",
            "## Variance between samples of one position",
            "",
            f"- Positions sampled several times: {consistency['positions_with_several_samples']}",
            f"- Share of samples choosing the most common act: "
            f"{_formatted(consistency['modal_act_share'])}",
            f"- Positions where any sample matched the real act: "
            f"{_formatted(consistency['any_sample_match'])}",
            f"- Median spread of word count: {_formatted(consistency['median_word_count_spread'], 1)}",
        ]
    style = summary.get("style_distance") or {}
    if style.get("measured"):
        lines += [
            "",
            "## Style distance (28 features, squared Mahalanobis, against real train turns)",
            "",
            f"- Generated turns: median "
            f"{_formatted(style['generated'].get('median_squared_distance'), 1)} "
            f"over {style['generated'].get('turn_count')} turns",
            f"- Held-out real turns: median "
            f"{_formatted(style['held_out_real'].get('median_squared_distance'), 1)} "
            f"over {style['held_out_real'].get('turn_count')} turns",
        ]
    comparison = summary.get("comparison")
    if comparison:
        lines += [
            "",
            f"## Paired comparison with `{summary.get('compared_with')}` (this run minus that run)",
            "",
            "| Metric | That run | This run | Difference | 95% interval | Significant |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for metric, result in comparison.items():
            if not result.get("shared_position_count"):
                continue
            lines.append(
                f"| {metric} | {_formatted(result['first_mean'])} | "
                f"{_formatted(result['second_mean'])} | "
                f"{_formatted(result['mean_difference'])} | "
                f"{_formatted(result['interval_low'])} to {_formatted(result['interval_high'])} | "
                f"{'yes' if result['significant'] else 'no'} |"
            )
    return "\n".join(lines) + "\n"
