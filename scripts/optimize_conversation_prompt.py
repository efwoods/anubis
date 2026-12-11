#!/usr/bin/env python
"""Improve the conversation behaviour of an avatar by measured prompt edits.

A reflective loop over the development split:

1. Score the current prompt on a fixed set of development positions.
2. Show a proposer model the measured gaps and the worst turns, and ask for
   ONE revised ``CONVERSATION GUIDANCE`` section (and, optionally, existing
   blocks to drop).
3. Score the proposed prompt on the SAME positions and compare paired. The
   proposal is kept only when the paired interval shows an improvement;
   otherwise the proposal is discarded and the next round starts from the
   kept prompt.

After the last round the kept prompt and the starting prompt are both scored
once on the test split, which no round has seen. Every call goes through the
evaluation cache and the whole loop stops at ``--budget-usd``.

    docker exec anubis-langgraph-api-dev-1 python \\
        scripts/optimize_conversation_prompt.py --assistant-id <id> --rounds 4

The kept variant is written to ``data/evaluations/<assistant_id>/optimization/
<label>/kept_variant.json`` and can be passed to
``evaluate_conversation_behaviour.py --prompt-variant file:<path>``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from typing import Any, Dict, List

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

import evaluate_conversation_behaviour as evaluation  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.anubis.utils.context import GlobalContext  # noqa: E402
from src.anubis.utils.evaluation.conversation_behaviour import (  # noqa: E402
    CONVERSATION_ACTS,
    length_log_ratio,
)

GUIDANCE_SECTION_TITLE = "CONVERSATION GUIDANCE"
DROPPABLE_SECTIONS = ("CLOSING_REMINDER",)

PROPOSER_SYSTEM_PROMPT = """\
<ROLE>
You improve the system prompt of an avatar that speaks as a real person hosting a conversation.
</ROLE>

<TASK>
MEASUREMENTS compares the turns the avatar generated with the turns the real person spoke at the same positions of real conversations. FAILURES lists positions where the generated turn did a different thing than the real turn. CURRENT_GUIDANCE is the guidance section the avatar was given. Write a revised guidance section that closes the largest measured gap between the generated turns and the real turns.
</TASK>

<RULES>
State behaviour the avatar must show, with the measured proportions of the real person where a proportion helps. Address the single largest gap first.
Write at most 180 words.
Never use a pronoun for the avatar or for the conversation partner: write "the host" and "the guest" on every reference.
Do not mention measurements, positions, labels or the names of conversation acts; describe the behaviour in plain words.
Do not include an example turn copied from FAILURES.
EARLIER_PROPOSALS lists the guidance sections already tried, with what each measurably improved and measurably worsened. A proposal is kept only when the proposal measurably improves at least one of act_match, question_match and length, and measurably worsens none. Do not repeat a discarded proposal; correct what the discarded proposal worsened. The share of host turns ending in a question must move toward the real share, not past the real share.
Name a block in dropped_blocks only when the text of the block, shown in DROPPABLE_BLOCKS, instructs the avatar against a behaviour the real person shows often.
</RULES>
"""


class GuidanceProposal(BaseModel):
    """One revised guidance section."""

    largest_gap: str = Field(description="The measured gap the revision addresses, in one sentence.")
    guidance_text: str = Field(description="The full revised guidance section.")
    dropped_blocks: List[str] = Field(
        default_factory=list, description="Names from DROPPABLE_BLOCKS to remove, or empty."
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--assistant-id", required=True)
    parser.add_argument("--corpus-name", default="lex_fridman")
    parser.add_argument("--rounds", "--maximum-rounds", dest="rounds", type=int, default=4)
    parser.add_argument("--contexts", type=int, default=80)
    parser.add_argument("--test-contexts", type=int, default=120)
    parser.add_argument("--failures-shown", type=int, default=12)
    parser.add_argument("--budget-usd", type=float, default=3.0)
    parser.add_argument("--proposer-model", default=None,
                        help="Model that writes the proposals; default the inference model.")
    parser.add_argument("--starting-variant", default="avatar",
                        help="avatar, or file:<path> of a variant to start from.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label", default=None)
    return parser.parse_args()


def read_traces(run_directory: str) -> List[Dict[str, Any]]:
    with open(os.path.join(run_directory, "traces.jsonl"), encoding="utf-8") as traces_file:
        return [json.loads(line) for line in traces_file]


def worst_failures(traces: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    """The turns that chose a different act, largest length error first."""
    failures = [
        trace
        for trace in traces
        if trace.get("real_act") and trace.get("generated_act")
        and trace["real_act"] != trace["generated_act"]
    ]
    failures.sort(
        key=lambda trace: -abs(length_log_ratio(trace["generated_text"], trace["real_text"]))
    )
    return failures[:count]


def proposer_human_message(
    summary: Dict[str, Any],
    failures: List[Dict[str, Any]],
    current_guidance: str,
    earlier_proposals: str = "(none)",
) -> str:
    metrics = summary["metrics"]
    measurement_lines = [
        f"Share of turns ending in a question: real {metrics['real_question_rate']:.2f}, "
        f"generated {metrics['generated_question_rate']:.2f}",
        f"Median words in a turn: real {metrics['median_real_word_count']:.0f}, "
        f"generated {metrics['median_generated_word_count']:.0f}",
        "Share of turns by what the turn does (real, generated):",
    ]
    for act in CONVERSATION_ACTS:
        measurement_lines.append(
            f"  {act}: {metrics['real_act_distribution'].get(act, 0.0):.2f}, "
            f"{metrics['generated_act_distribution'].get(act, 0.0):.2f}"
        )
    failure_blocks = []
    for number, failure in enumerate(failures, start=1):
        failure_blocks.append(
            f'<FAILURE number="{number}">\n'
            f"<GUEST_TURN_END>{failure.get('partner_turn_end', '')[-400:]}</GUEST_TURN_END>\n"
            f"<REAL_HOST_TURN>{failure['real_text'][:500]}</REAL_HOST_TURN>\n"
            f"<GENERATED_HOST_TURN>{failure['generated_text'][:500]}</GENERATED_HOST_TURN>\n"
            "</FAILURE>"
        )
    return (
        "<MEASUREMENTS>\n" + "\n".join(measurement_lines) + "\n</MEASUREMENTS>\n\n"
        "<FAILURES>\n" + "\n".join(failure_blocks) + "\n</FAILURES>\n\n"
        f"<CURRENT_GUIDANCE>\n{current_guidance or '(none)'}\n</CURRENT_GUIDANCE>\n\n"
        f"<EARLIER_PROPOSALS>\n{earlier_proposals}\n</EARLIER_PROPOSALS>\n\n"
        "<DROPPABLE_BLOCKS>\nCLOSING_REMINDER: the closing block of the system prompt, which "
        "says to write normal conversational paragraphs and never to end with a follow-up "
        "question or an offer to continue.\n</DROPPABLE_BLOCKS>"
    )


# For each paired metric: +1 when a higher number is the better number.
METRIC_DIRECTIONS = {"act_match": 1, "question_match": 1, "absolute_length_log_ratio": -1}


def significant_changes(comparison: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    """The paired metrics a proposal measurably improved and measurably worsened."""
    changes: Dict[str, List[str]] = {"improved": [], "worsened": []}
    for metric, direction in METRIC_DIRECTIONS.items():
        result = comparison.get(metric) or {}
        if not result.get("shared_position_count") or not result.get("significant"):
            continue
        better = result["mean_difference"] * direction > 0
        changes["improved" if better else "worsened"].append(metric)
    return changes


def proposal_is_an_improvement(comparison: Dict[str, Dict[str, Any]]) -> bool:
    """Keep a proposal only for a measured gain that costs no measured loss.

    At least one paired metric must improve with an interval that excludes
    zero, and no paired metric may worsen with an interval that excludes zero.
    The first version of the rule ignored the question metric and kept a
    proposal that shortened the turns and made the avatar ask a question at
    nearly every position.
    """
    changes = significant_changes(comparison)
    return bool(changes["improved"]) and not changes["worsened"]


def earlier_proposals_text(log: List[Dict[str, Any]]) -> str:
    """What each earlier proposal said and what the proposal measurably did."""
    if not log:
        return "(none)"
    blocks = []
    for entry in log:
        changes = significant_changes(entry["comparison_with_kept_prompt"] or {})
        blocks.append(
            f'<PROPOSAL round="{entry["round"]}" outcome="{"kept" if entry["kept"] else "discarded"}">\n'
            f"<GUIDANCE>{entry['guidance_text']}</GUIDANCE>\n"
            f"<MEASURABLY_IMPROVED>{', '.join(changes['improved']) or 'nothing'}</MEASURABLY_IMPROVED>\n"
            f"<MEASURABLY_WORSENED>{', '.join(changes['worsened']) or 'nothing'}</MEASURABLY_WORSENED>\n"
            f"<QUESTION_RATE_AFTER>{entry['generated_question_rate']:.2f}</QUESTION_RATE_AFTER>\n"
            f"<MEDIAN_WORDS_AFTER>{entry['median_generated_word_count']:.0f}</MEDIAN_WORDS_AFTER>\n"
            "</PROPOSAL>"
        )
    return "\n".join(blocks)


async def optimize(arguments: argparse.Namespace) -> int:
    global_context = GlobalContext()
    label = arguments.label or datetime.now(tz=UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    work_directory = os.path.join(
        REPOSITORY_ROOT, "data", "evaluations", arguments.assistant_id, "optimization", label
    )
    os.makedirs(work_directory, exist_ok=True)
    spent_usd = 0.0
    log: List[Dict[str, Any]] = []

    def evaluation_arguments(variant: str, *, split: str, contexts: int, run_label: str,
                             compare_with: str | None) -> argparse.Namespace:
        argument_list = [
            "--assistant-id", arguments.assistant_id,
            "--corpus-name", arguments.corpus_name,
            "--split", split,
            "--contexts", str(contexts),
            "--probe-contexts", "0",
            "--seed", str(arguments.seed),
            "--prompt-variant", variant,
            "--run-label", run_label,
            "--no-style",
            "--budget-usd", f"{max(0.01, arguments.budget_usd - spent_usd):.4f}",
        ]
        if compare_with:
            argument_list += ["--compare-with", compare_with]
        return evaluation.parse_arguments(argument_list)

    async def evaluate(variant: str, **keywords: Any) -> Dict[str, Any]:
        nonlocal spent_usd
        summary = await evaluation.run_evaluation(evaluation_arguments(variant, **keywords))
        spent_usd += float(summary["ledger"]["spent_usd"])
        return summary

    from langchain_openai import ChatOpenAI

    proposer_model_name = arguments.proposer_model or global_context.model
    proposer = ChatOpenAI(
        model=proposer_model_name,
        base_url=global_context.llm_provider_base_url,
        api_key=global_context.llm_provider_api_key,
    ).with_structured_output(GuidanceProposal)

    kept_variant_specification = arguments.starting_variant
    kept_definition: Dict[str, Any] = {"name": "starting_prompt"}
    if arguments.starting_variant.startswith("file:"):
        with open(arguments.starting_variant[5:], encoding="utf-8") as variant_file:
            kept_definition = json.load(variant_file)
    kept_summary = await evaluate(
        kept_variant_specification, split="development", contexts=arguments.contexts,
        run_label=f"optimization_{label}_round_0", compare_with=None,
    )
    starting_summary = kept_summary

    for round_number in range(1, arguments.rounds + 1):
        if spent_usd >= arguments.budget_usd:
            print(f"The budget of ${arguments.budget_usd:.2f} is spent; stopping the rounds.")
            break
        current_guidance = (kept_definition.get("appended_role_sections") or {}).get(
            GUIDANCE_SECTION_TITLE, ""
        )
        failures = worst_failures(
            read_traces(kept_summary["output_directory"]), arguments.failures_shown
        )
        proposal = await proposer.ainvoke(
            [
                ("system", PROPOSER_SYSTEM_PROMPT),
                (
                    "human",
                    proposer_human_message(
                        kept_summary, failures, current_guidance, earlier_proposals_text(log)
                    ),
                ),
            ],
            config={"callbacks": []},
        )
        candidate_definition = {
            **{key: value for key, value in kept_definition.items() if key != "name"},
            "name": f"optimization_round_{round_number}",
            "appended_role_sections": {
                **(kept_definition.get("appended_role_sections") or {}),
                GUIDANCE_SECTION_TITLE: proposal.guidance_text.strip(),
            },
            "dropped_sections": sorted(
                set(kept_definition.get("dropped_sections") or [])
                | {block for block in proposal.dropped_blocks if block in DROPPABLE_SECTIONS}
            ),
        }
        candidate_path = os.path.join(work_directory, f"round_{round_number}_variant.json")
        with open(candidate_path, "w", encoding="utf-8") as candidate_file:
            json.dump(candidate_definition, candidate_file, indent=2)
        candidate_summary = await evaluate(
            f"file:{candidate_path}", split="development", contexts=arguments.contexts,
            run_label=f"optimization_{label}_round_{round_number}",
            compare_with=kept_summary["output_directory"],
        )
        kept = proposal_is_an_improvement(candidate_summary.get("comparison") or {})
        log.append(
            {
                "round": round_number,
                "largest_gap": proposal.largest_gap,
                "guidance_text": proposal.guidance_text,
                "dropped_blocks": candidate_definition["dropped_sections"],
                "comparison_with_kept_prompt": candidate_summary.get("comparison"),
                "act_agreement": candidate_summary["metrics"]["act_agreement"],
                "generated_question_rate": candidate_summary["metrics"]["generated_question_rate"],
                "median_generated_word_count": candidate_summary["metrics"][
                    "median_generated_word_count"
                ],
                "kept": kept,
            }
        )
        print(f"Round {round_number}: {'KEPT' if kept else 'discarded'} — {proposal.largest_gap}")
        if kept:
            kept_definition = candidate_definition
            kept_summary = candidate_summary
            kept_variant_specification = f"file:{candidate_path}"

    result: Dict[str, Any] = {
        "label": label,
        "proposer_model": proposer_model_name,
        "rounds": log,
        "development": {
            "starting_act_agreement": starting_summary["metrics"]["act_agreement"],
            "kept_act_agreement": kept_summary["metrics"]["act_agreement"],
        },
    }
    kept_path = os.path.join(work_directory, "kept_variant.json")
    with open(kept_path, "w", encoding="utf-8") as kept_file:
        json.dump({**kept_definition, "name": f"optimized_{label}"}, kept_file, indent=2)
    if kept_variant_specification != arguments.starting_variant and spent_usd < arguments.budget_usd:
        test_start = await evaluate(
            arguments.starting_variant, split="test", contexts=arguments.test_contexts,
            run_label=f"optimization_{label}_test_starting", compare_with=None,
        )
        test_kept = await evaluate(
            f"file:{kept_path}", split="test", contexts=arguments.test_contexts,
            run_label=f"optimization_{label}_test_kept",
            compare_with=test_start["output_directory"],
        )
        result["test"] = {
            "starting_act_agreement": test_start["metrics"]["act_agreement"],
            "kept_act_agreement": test_kept["metrics"]["act_agreement"],
            "comparison": test_kept.get("comparison"),
        }
    result["spent_usd"] = round(spent_usd, 6)
    with open(os.path.join(work_directory, "optimization.json"), "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(json.dumps({key: value for key, value in result.items() if key != "rounds"}, indent=2))
    print(f"Kept variant: {kept_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(optimize(parse_arguments())))
