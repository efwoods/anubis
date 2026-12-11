#!/usr/bin/env python
"""Measure what each section of the system prompt does to conversation behaviour.

Runs the avatar prompt once, then once more for every named section with the
section dropped, on the same positions. Each dropped-section run is compared
with the full prompt by the paired bootstrap, so the table shows which section
moves which behaviour, and whether the move is larger than the noise. Reading
a trace cannot answer that question; removing the section can.

    docker exec anubis-langgraph-api-dev-1 python \\
        scripts/attribute_conversation_behaviour.py --assistant-id <id> --contexts 60

Every extra argument is passed to ``evaluate_conversation_behaviour.py``
(``--contexts``, ``--budget-usd``, ``--split``, ``--seed``, ...).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import evaluate_conversation_behaviour as evaluation  # noqa: E402

from src.anubis.utils.evaluation.conversation_behaviour import PAIRED_METRICS  # noqa: E402

DEFAULT_SECTIONS = (
    "CLOSING_REMINDER",
    "STYLE",
    "DIRECT QUOTES",
    "YOUR IDENTITY",
    "RETRIEVED KNOWLEDGE",
    "ANALYZED TRAITS",
    "INSTRUCTIONS",
    "RESTRICTIONS",
)


def render_attribution_table(rows: List[Dict[str, Any]]) -> str:
    """One line per dropped section: the change against the full prompt."""
    lines = [
        "| Dropped section | " + " | ".join(PAIRED_METRICS) + " |",
        "| --- |" + " --- |" * len(PAIRED_METRICS),
    ]
    for row in rows:
        cells = []
        for metric in PAIRED_METRICS:
            result = (row["comparison"] or {}).get(metric) or {}
            if not result.get("shared_position_count"):
                cells.append("not measured")
                continue
            mark = " *" if result["significant"] else ""
            cells.append(
                f"{result['mean_difference']:+.3f} "
                f"({result['interval_low']:+.3f} to {result['interval_high']:+.3f}){mark}"
            )
        lines.append(f"| {row['section']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "Each cell is the dropped-section run minus the full prompt, with the 95% "
        "interval; * marks an interval that excludes zero. For act_match and "
        "question_match a positive change is an improvement from dropping the "
        "section; for absolute_length_log_ratio a negative change is the improvement."
    )
    return "\n".join(lines)


async def attribute(sections: List[str], passed_arguments: List[str], label: str) -> int:
    # Every run needs a directory of the run's own: one shared run label would
    # make each dropped-section run overwrite the full-prompt run.
    baseline_arguments = evaluation.parse_arguments(
        [
            *passed_arguments,
            "--prompt-variant",
            "avatar",
            "--probe-contexts",
            "0",
            "--run-label",
            f"{label}_full_prompt",
        ]
    )
    baseline = await evaluation.run_evaluation(baseline_arguments)
    if not baseline:
        return 0
    rows: List[Dict[str, Any]] = []
    for section in sections:
        section_arguments = evaluation.parse_arguments(
            [
                *passed_arguments,
                "--prompt-variant",
                f"drop:{section}",
                "--probe-contexts",
                "0",
                "--no-style",
                "--run-label",
                f"{label}_drop_{section.replace(' ', '_')}",
                "--compare-with",
                baseline["output_directory"],
            ]
        )
        summary = await evaluation.run_evaluation(section_arguments)
        rows.append(
            {
                "section": section,
                "comparison": summary.get("comparison"),
                "metrics": {
                    key: summary["metrics"].get(key)
                    for key in ("act_agreement", "generated_question_rate",
                                "median_generated_word_count")
                },
                "spent_usd": summary["ledger"]["spent_usd"],
            }
        )
    table = render_attribution_table(rows)
    attribution_path = os.path.join(baseline["output_directory"], "section_attribution.md")
    with open(attribution_path, "w", encoding="utf-8") as attribution_file:
        attribution_file.write(table + "\n")
    with open(
        os.path.join(baseline["output_directory"], "section_attribution.json"),
        "w",
        encoding="utf-8",
    ) as attribution_file:
        json.dump(rows, attribution_file, indent=2)
    print(table)
    print(f"Attribution written to {attribution_path}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sections", default=",".join(DEFAULT_SECTIONS),
                        help="Comma-separated section names to drop, one run for each.")
    parser.add_argument("--label", default="attribution",
                        help="Prefix of the run directories this attribution writes.")
    own_arguments, passed = parser.parse_known_args()
    if "--run-label" in passed:
        parser.error("Use --label: every run of the attribution gets a run label of the run's own.")
    chosen = [section.strip() for section in own_arguments.sections.split(",") if section.strip()]
    raise SystemExit(asyncio.run(attribute(chosen, passed, own_arguments.label)))
