#!/usr/bin/env python
"""Score what an avatar does next in a conversation against what the person did.

For each sampled position of a held-out published episode, the model receives
the REAL conversation up to the position and generates only the next turn of
the avatar. The generated turn is compared with the turn the person really
spoke: the conversation act (labelled blind by the classification model), the
length, whether the turn is a question, and the style distance.

Costs are bounded three ways: every model call is cached on the call's whole
content (an unchanged variant re-runs for nothing), the run stops at
``--budget-usd``, and ``--dry-run`` prints the projected price and calls no
model. Only the first ``--probe-contexts`` positions are sampled
``--probe-samples`` times; every other position is sampled once.

The store URI names ``host.docker.internal``, so the usual invocation is from
inside the development API container:

    docker exec anubis-langgraph-api-dev-1 python \\
        scripts/evaluate_conversation_behaviour.py --assistant-id <id> --dry-run

    docker exec anubis-langgraph-api-dev-1 python \\
        scripts/evaluate_conversation_behaviour.py --assistant-id <id> \\
        --prompt-variant "drop:DIRECT QUOTES" --compare-with <run directory>

Output goes to ``data/evaluations/<assistant_id>/<run label>/``:
``traces.jsonl`` (one line per generated turn), ``summary.json`` and
``report.md``. No trace is sent to LangSmith.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any, Dict, List, Tuple

# Evaluation must never consume LangSmith traces. Set before any LangChain
# import reads the environment.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPOSITORY_ROOT)

from src.anubis.utils.context import GlobalContext  # noqa: E402
from src.anubis.utils.evaluation.conversation_behaviour import (  # noqa: E402
    ScoredTurn,
    act_labelling_item,
    compare_runs,
    floor_act_agreement,
    most_frequent_act_by_partner_turn_type,
    partner_turn_type,
    render_behaviour_report,
    style_distance_summary,
    summarize_scored_turns,
)
from src.anubis.utils.evaluation.conversation_corpus import (  # noqa: E402
    SPLIT_NAMES,
    TRAIN_SPLIT,
    ConversationEpisode,
    ReplayContext,
    episodes_named_in_sources,
    read_conversation_episodes,
    read_split_manifest,
    sample_replay_contexts,
    word_count,
)
from src.anubis.utils.evaluation.conversation_replay import (  # noqa: E402
    PromptVariant,
    build_labelling_model,
    build_reply_model,
    estimated_token_count,
    generate_turn,
    generation_key_payload,
    label_conversation_acts,
    parse_prompt_variant,
    replay_history,
    replay_request_messages,
    replay_system_parts,
    retrieval_query_for,
)
from src.anubis.utils.evaluation.evaluation_call_cache import (  # noqa: E402
    EvaluationBudgetExceeded,
    EvaluationCallCache,
    call_key,
)

# The dry run prices a generated turn at this many completion tokens; the
# median real turn of the host is about 16 words.
_DRY_RUN_COMPLETION_TOKENS = 150


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--assistant-id", default=None,
                        help="The avatar under test. Not needed for --prompt-variant "
                        "base_model, which sends no avatar prompt.")
    parser.add_argument("--corpus-name", default="lex_fridman")
    parser.add_argument("--split", default="development", choices=SPLIT_NAMES)
    parser.add_argument("--contexts", type=int, default=200)
    parser.add_argument("--probe-contexts", type=int, default=30)
    parser.add_argument("--probe-samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-usd", type=float, default=5.0)
    parser.add_argument("--prompt-variant", default="avatar")
    parser.add_argument("--model", default=None,
                        help="Reply model name; the default is the configured inference model.")
    parser.add_argument("--maximum-context-turns", type=int, default=12)
    parser.add_argument("--floor-train-turns", type=int, default=300,
                        help="Real train turns labelled once for the floor; 0 skips the floor.")
    parser.add_argument("--no-style", action="store_true",
                        help="Skip the style distance (local computation, no model call).")
    parser.add_argument("--compare-with", default=None,
                        help="Directory of an earlier run to compare with, paired by position.")
    parser.add_argument("--allow-ingested-episodes", action="store_true",
                        help="Score episodes the avatar already ingested (measures memory).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the positions and the projected price; call no model.")
    parser.add_argument("--run-label", default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--episode-id", action="append", default=None,
                        help="Score only this episode of the split; repeatable.")
    return parser


def parse_arguments(argument_list: List[str] | None = None) -> argparse.Namespace:
    return build_argument_parser().parse_args(argument_list)


def read_avatar_record(
    store_uri: str, assistant_id: str, episodes: List[ConversationEpisode]
) -> Dict[str, Any]:
    """Read the avatar's name, owner, store fingerprint and ingested episodes."""
    import psycopg

    with psycopg.connect(store_uri, autocommit=True, connect_timeout=15) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "select name, metadata->>'user_id', metadata->>'description' "
                "from assistant where assistant_id = %s",
                (assistant_id,),
            )
            assistant_row = cursor.fetchone()
            if assistant_row is None:
                raise SystemExit(f"No avatar with assistant_id {assistant_id}")
            avatar_name, owner_user_id, description = assistant_row
            prefix = f"{owner_user_id}.{assistant_id}.%"
            cursor.execute(
                "select count(*), coalesce(max(updated_at)::text, '') from store "
                "where prefix like %s",
                (prefix,),
            )
            row_count, newest_update = cursor.fetchone() or (0, "")
            ingested_sources: List[str] = []
            for episode in episodes:
                cursor.execute(
                    "select 1 from store where prefix like %s and value::text like %s limit 1",
                    (prefix, f"%{episode.episode_id}%"),
                )
                if cursor.fetchone() is not None:
                    ingested_sources.append(episode.source_url)
    return {
        "avatar_name": avatar_name,
        "owner_user_id": owner_user_id,
        "description": description,
        "store_fingerprint": f"{row_count}:{newest_update}",
        "ingested_episode_ids": episodes_named_in_sources(episodes, ingested_sources),
    }


async def build_system_prompts(
    contexts: List[ReplayContext],
    episodes_by_id: Dict[str, ConversationEpisode],
    *,
    avatar: Dict[str, Any],
    assistant_id: str,
    cache: EvaluationCallCache,
    global_context: GlobalContext,
) -> Dict[str, Tuple[str, int | None]]:
    """Build the production system prompt of every position (store reads only)."""
    from langgraph.store.base import IndexConfig
    from langgraph.store.postgres import AsyncPostgresStore

    from src.anubis.utils.nodes import build_system_message_outside_graph
    from src.anubis.utils.prompts.system_prompts import PER_TURN_SECTION_START_KEY

    prompts: Dict[str, Tuple[str, int | None]] = {}
    missing: List[Tuple[ReplayContext, str, Dict[str, Any]]] = []
    for context in contexts:
        episode = episodes_by_id[context.episode_id]
        key_payload = {
            "assistant_id": assistant_id,
            "store_fingerprint": avatar["store_fingerprint"],
            "retrieval_query": retrieval_query_for(episode, context),
            "guest_name": episode.guest_name,
        }
        key = call_key({"kind": "system_prompt", **key_payload})
        cached_record = cache.read(key)
        if cached_record is not None:
            prompts[context.context_id] = (
                cached_record["text"],
                cached_record.get("per_turn_section_start"),
            )
        else:
            missing.append((context, key, key_payload))
    if not missing:
        return prompts
    async with AsyncPostgresStore.from_conn_string(
        global_context.async_postgres_store_uri,
        index=IndexConfig(
            dims=640,
            embed="huggingface:" + global_context.embedding_model,
            fields=["document.kwargs.page_content"],
        ),
    ) as store:
        for context, key, key_payload in missing:
            assistant_config = {
                "configurable": {
                    "user_id": avatar["owner_user_id"],
                    "assistant_id": assistant_id,
                    "assistant_ctx": {
                        "name": avatar["avatar_name"],
                        "description": avatar["description"],
                        "metadata": {"user_id": avatar["owner_user_id"]},
                    },
                    "user_ctx": {"name": key_payload["guest_name"] or "Guest"},
                }
            }
            system_message = await build_system_message_outside_graph(
                store, assistant_config, key_payload["retrieval_query"]
            )
            offset = (system_message.additional_kwargs or {}).get(PER_TURN_SECTION_START_KEY)
            record = {
                "text": str(system_message.content),
                "per_turn_section_start": offset if isinstance(offset, int) else None,
            }
            cache.write(key, kind="system_prompt", record=record, cost_usd=0.0)
            prompts[context.context_id] = (record["text"], record["per_turn_section_start"])
    return prompts


def read_scored_turns(run_directory: str) -> List[ScoredTurn]:
    scored_turns: List[ScoredTurn] = []
    with open(os.path.join(run_directory, "traces.jsonl"), encoding="utf-8") as traces_file:
        for line in traces_file:
            record = json.loads(line)
            scored_turns.append(
                ScoredTurn(
                    context_id=record["context_id"],
                    sample_index=record["sample_index"],
                    position=record["position"],
                    partner_turn_type=record["partner_turn_type"],
                    real_text=record["real_text"],
                    generated_text=record["generated_text"],
                    real_act=record.get("real_act"),
                    generated_act=record.get("generated_act"),
                )
            )
    return scored_turns


async def run_evaluation(arguments: argparse.Namespace) -> Dict[str, Any]:
    """Run one evaluation and return the summary (empty for a dry run).

    The returned summary carries ``output_directory``, so a calling script
    (section attribution, prompt optimisation, the episode watcher) can pass
    the run to ``--compare-with`` of a later run.
    """
    global_context = GlobalContext()
    variant: PromptVariant = parse_prompt_variant(arguments.prompt_variant)
    corpus_directory = os.path.join(
        REPOSITORY_ROOT, "data", "conversation_corpus", arguments.corpus_name
    )
    episodes = read_conversation_episodes(corpus_directory, split=arguments.split)
    if arguments.episode_id:
        episodes = [
            episode for episode in episodes if episode.episode_id in set(arguments.episode_id)
        ]
        if not episodes:
            raise SystemExit(
                f"None of {arguments.episode_id} is an episode of the {arguments.split} split."
            )
    episodes_by_id = {episode.episode_id: episode for episode in episodes}
    if arguments.assistant_id:
        avatar = read_avatar_record(
            global_context.async_postgres_store_uri, arguments.assistant_id, episodes
        )
    elif not variant.uses_avatar_prompt:
        # The base model line needs no avatar: the name of the person comes
        # from the corpus, and the run is filed under the corpus name.
        avatar = {
            "avatar_name": read_split_manifest(corpus_directory)["avatar_name"],
            "owner_user_id": None,
            "description": None,
            "store_fingerprint": "no avatar",
            "ingested_episode_ids": [],
        }
        arguments.assistant_id = f"no_avatar_{arguments.corpus_name}"
    else:
        raise SystemExit("--assistant-id is required for every variant except base_model.")
    if avatar["ingested_episode_ids"] and not arguments.allow_ingested_episodes:
        raise SystemExit(
            "The avatar has already ingested episodes of the "
            f"{arguments.split} split: {avatar['ingested_episode_ids']}. Scoring an ingested "
            "episode measures memory, not behaviour. Pass --allow-ingested-episodes to "
            "score the ingested episodes anyway."
        )

    contexts = sample_replay_contexts(episodes, count=arguments.contexts, seed=arguments.seed)
    probe_context_ids = {
        context.context_id
        for context in sample_replay_contexts(
            episodes, count=min(arguments.probe_contexts, arguments.contexts), seed=arguments.seed
        )
    }
    sample_counts = {
        context.context_id: (
            max(1, arguments.probe_samples) if context.context_id in probe_context_ids else 1
        )
        for context in contexts
    }

    evaluations_directory = os.path.join(
        REPOSITORY_ROOT, "data", "evaluations", arguments.assistant_id
    )
    cache = EvaluationCallCache(
        os.path.join(evaluations_directory, "evaluation_call_cache.sqlite"),
        budget_usd=arguments.budget_usd,
    )
    reply_model, reply_model_name = build_reply_model(global_context, model_name=arguments.model)

    print(f"Avatar: {avatar['avatar_name']} ({arguments.assistant_id})")
    print(f"Variant: {variant.name}; reply model: {reply_model_name}; split: {arguments.split}")
    print(
        f"Positions: {len(contexts)} from {len(episodes)} episodes; "
        f"generated turns: {sum(sample_counts.values())}"
    )

    system_prompts: Dict[str, Tuple[str, int | None]] = {}
    if variant.uses_avatar_prompt:
        system_prompts = await build_system_prompts(
            contexts,
            episodes_by_id,
            avatar=avatar,
            assistant_id=arguments.assistant_id,
            cache=cache,
            global_context=global_context,
        )

    requests: List[Tuple[ReplayContext, int, List[Dict[str, str]]]] = []
    for context in contexts:
        episode = episodes_by_id[context.episode_id]
        system_text, offset = system_prompts.get(context.context_id, ("", None))
        fixed_part, per_turn_part = replay_system_parts(
            system_text,
            offset,
            variant=variant,
            avatar_name=avatar["avatar_name"],
            guest_name=episode.guest_name,
        )
        messages = replay_request_messages(
            fixed_part,
            per_turn_part,
            replay_history(
                episode, context, maximum_context_turns=arguments.maximum_context_turns
            ),
        )
        for sample_index in range(sample_counts[context.context_id]):
            requests.append((context, sample_index, messages))

    from src.anubis.utils.billing.metering import resolve_model_token_prices

    prompt_price, completion_price, _, _ = resolve_model_token_prices(
        reply_model_name, global_context
    )
    unpaid_requests = [
        (context, sample_index, messages)
        for context, sample_index, messages in requests
        if not cache.holds(
            call_key(
                {
                    "kind": "replay_generation",
                    **generation_key_payload(
                        messages, model_name=reply_model_name, sample_index=sample_index
                    ),
                }
            )
        )
    ]
    projected_generation_cost = sum(
        estimated_token_count(messages) * prompt_price
        + _DRY_RUN_COMPLETION_TOKENS * completion_price
        for _, _, messages in unpaid_requests
    )
    print(
        f"Generation calls not yet in the cache: {len(unpaid_requests)} of {len(requests)}; "
        f"projected price at the uncached rate: ${projected_generation_cost:.4f} "
        "(labelling adds about one classification call for every 20 turns)"
    )
    if arguments.dry_run:
        for context in contexts[:10]:
            episode = episodes_by_id[context.episode_id]
            print(
                f"  {context.context_id} [{context.position}] "
                f"real turn: {episode.turns[context.turn_index].text[:90]!r}"
            )
        print("Dry run: no model was called.")
        cache.close()
        return {}

    semaphore = asyncio.Semaphore(arguments.concurrency)
    budget_was_reached = False

    async def generate(
        request: Tuple[ReplayContext, int, List[Dict[str, str]]],
    ) -> Tuple[ReplayContext, int, Dict[str, Any] | None]:
        nonlocal budget_was_reached
        context, sample_index, messages = request
        async with semaphore:
            try:
                record = await generate_turn(
                    messages,
                    cache=cache,
                    reply_model=reply_model,
                    model_name=reply_model_name,
                    context=global_context,
                    sample_index=sample_index,
                )
            except EvaluationBudgetExceeded:
                budget_was_reached = True
                return context, sample_index, None
            except Exception as generation_error:  # noqa: BLE001 - one position must not end the run
                print(f"  generation failed for {context.context_id}: {generation_error}")
                return context, sample_index, None
        return context, sample_index, record

    # The first request runs alone so the fixed part of the prompt is in the
    # provider's prompt cache before the concurrent requests are sent.
    generated = [await generate(requests[0])] if requests else []
    generated += await asyncio.gather(*(generate(request) for request in requests[1:]))
    completed = [
        (context, sample_index, record)
        for context, sample_index, record in generated
        if record is not None and record.get("text")
    ]
    if budget_was_reached:
        print(f"The budget of ${arguments.budget_usd:.2f} was reached; scoring the finished turns.")

    labelling_model, labelling_model_name = build_labelling_model(global_context)
    real_items = []
    generated_items = []
    for context, _, record in completed:
        episode = episodes_by_id[context.episode_id]
        partner_text = episode.turns[context.turn_index - 1].text
        real_items.append(act_labelling_item(partner_text, episode.turns[context.turn_index].text))
        generated_items.append(act_labelling_item(partner_text, record["text"]))

    train_episodes: List[ConversationEpisode] = []
    floor_contexts: List[ReplayContext] = []
    floor_items = []
    if arguments.floor_train_turns > 0 or not arguments.no_style:
        train_episodes = read_conversation_episodes(corpus_directory, split=TRAIN_SPLIT)
    train_by_id = {episode.episode_id: episode for episode in train_episodes}
    if arguments.floor_train_turns > 0:
        floor_contexts = sample_replay_contexts(
            train_episodes, count=arguments.floor_train_turns, seed=arguments.seed
        )
        floor_items = [
            act_labelling_item(
                train_by_id[context.episode_id].turns[context.turn_index - 1].text,
                train_by_id[context.episode_id].turns[context.turn_index].text,
            )
            for context in floor_contexts
        ]
    try:
        all_labels = await label_conversation_acts(
            [*real_items, *generated_items, *floor_items],
            cache=cache,
            labelling_model=labelling_model,
            model_name=labelling_model_name,
            context=global_context,
        )
    except EvaluationBudgetExceeded:
        print("The budget was reached during labelling; unlabelled turns are left out.")
        all_labels = [None] * (len(real_items) + len(generated_items) + len(floor_items))
    real_labels = all_labels[: len(real_items)]
    generated_labels = all_labels[len(real_items) : len(real_items) + len(generated_items)]
    floor_labels = all_labels[len(real_items) + len(generated_items) :]

    scored_turns: List[ScoredTurn] = []
    for (context, sample_index, record), real_act, generated_act in zip(
        completed, real_labels, generated_labels, strict=True
    ):
        episode = episodes_by_id[context.episode_id]
        scored_turns.append(
            ScoredTurn(
                context_id=context.context_id,
                sample_index=sample_index,
                position=context.position,
                partner_turn_type=partner_turn_type(episode.turns[context.turn_index - 1].text),
                real_text=episode.turns[context.turn_index].text,
                generated_text=record["text"],
                real_act=real_act,
                generated_act=generated_act,
            )
        )

    run_label = arguments.run_label or (
        datetime.now(tz=UTC).strftime("%Y-%m-%dT%H-%M-%SZ") + "_" + variant.name
    )
    output_directory = os.path.join(evaluations_directory, run_label)
    os.makedirs(output_directory, exist_ok=True)
    with open(os.path.join(output_directory, "traces.jsonl"), "w", encoding="utf-8") as traces_file:
        for scored_turn, (context, _, record) in zip(scored_turns, completed, strict=True):
            episode = episodes_by_id[context.episode_id]
            traces_file.write(
                json.dumps(
                    {
                        **asdict(scored_turn),
                        "episode_title": episode.title,
                        "partner_turn_end": episode.turns[context.turn_index - 1].text[-600:],
                        "usage": record.get("usage"),
                        "cost_usd": record.get("cost_usd"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary: Dict[str, Any] = {
        "avatar_name": avatar["avatar_name"],
        "assistant_id": arguments.assistant_id,
        "variant": variant.name,
        "variant_definition": asdict(variant),
        "run_label": run_label,
        "split": arguments.split,
        "seed": arguments.seed,
        "model": reply_model_name,
        "labelling_model": labelling_model_name,
        "store_fingerprint": avatar["store_fingerprint"],
        "budget_was_reached": budget_was_reached,
        "metrics": summarize_scored_turns(scored_turns),
    }
    if floor_contexts:
        labelled_train_turns = [
            (
                partner_turn_type(
                    train_by_id[context.episode_id].turns[context.turn_index - 1].text
                ),
                label,
            )
            for context, label in zip(floor_contexts, floor_labels, strict=True)
            if label is not None
        ]
        most_frequent_act = most_frequent_act_by_partner_turn_type(labelled_train_turns)
        summary["floor_most_frequent_act"] = most_frequent_act
        summary["floor_act_agreement"] = floor_act_agreement(scored_turns, most_frequent_act)
    if not arguments.no_style:
        reference_texts = [
            turn.text
            for episode in train_episodes
            for turn in episode.turns
            if turn.role == "assistant" and 40 <= word_count(turn.text) <= 400
        ][:: max(1, len(train_episodes) // 4)][:600]
        summary["style_distance"] = style_distance_summary(
            [turn.generated_text for turn in scored_turns],
            [turn.real_text for turn in scored_turns if turn.sample_index == 0],
            reference_texts,
        )
    if arguments.compare_with:
        summary["compared_with"] = os.path.basename(os.path.normpath(arguments.compare_with))
        summary["comparison"] = compare_runs(
            read_scored_turns(arguments.compare_with), scored_turns, seed=arguments.seed
        )
    summary["ledger"] = cache.ledger()
    cache.close()

    with open(os.path.join(output_directory, "summary.json"), "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, ensure_ascii=False, indent=2)
    report = render_behaviour_report(summary)
    with open(os.path.join(output_directory, "report.md"), "w", encoding="utf-8") as report_file:
        report_file.write(report)
    print(report)
    print(f"Run written to {output_directory}")
    summary["output_directory"] = output_directory
    return summary


if __name__ == "__main__":
    asyncio.run(run_evaluation(parse_arguments()))
