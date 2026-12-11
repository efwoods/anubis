#!/usr/bin/env python
"""Derive the conversation behaviour profile of a person from real train turns.

Samples real turns of the train split, labels each turn with a conversation
act (the labels are cached, so a turn is paid for once), counts the habits and
writes, beside the corpus:

    behaviour_profile.json                    the counts
    behaviour_profile_section.txt             the rendered prompt section
    behaviour_profile_variant.json            a variant for --prompt-variant file:<path>
    behaviour_profile_base_model_variant.json the same section on the base model

    docker exec anubis-langgraph-api-dev-1 python \\
        scripts/build_conversation_behaviour_profile.py --train-turns 600
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPOSITORY_ROOT)

from src.anubis.utils.context import GlobalContext  # noqa: E402
from src.anubis.utils.evaluation.conversation_behaviour import (  # noqa: E402
    act_labelling_item,
    partner_turn_type,
)
from src.anubis.utils.evaluation.conversation_behaviour_profile import (  # noqa: E402
    BEHAVIOUR_PROFILE_SECTION_TITLE,
    LabelledRealTurn,
    build_behaviour_profile,
    render_behaviour_profile,
)
from src.anubis.utils.evaluation.conversation_corpus import (  # noqa: E402
    TRAIN_SPLIT,
    read_conversation_episodes,
    read_split_manifest,
    sample_replay_contexts,
)
from src.anubis.utils.evaluation.conversation_replay import (  # noqa: E402
    build_labelling_model,
    label_conversation_acts,
)
from src.anubis.utils.evaluation.evaluation_call_cache import EvaluationCallCache  # noqa: E402


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus-name", default="lex_fridman")
    parser.add_argument("--train-turns", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-usd", type=float, default=1.0)
    parser.add_argument("--assistant-id", default=None,
                        help="Also store the profile on this avatar, where the system prompt "
                        "reads the profile when CONVERSATION_BEHAVIOUR_PROFILE_ENABLED is TRUE.")
    return parser.parse_args()


async def store_profile(
    assistant_id: str, profile: dict, section: str, global_context: GlobalContext
) -> None:
    """Store the profile on the avatar, under the creator of the avatar."""
    import psycopg
    from langgraph.store.base import IndexConfig
    from langgraph.store.postgres import AsyncPostgresStore

    from src.anubis.utils.evaluation.conversation_behaviour_profile import (
        write_conversation_behaviour_profile,
    )

    with psycopg.connect(
        global_context.async_postgres_store_uri, autocommit=True, connect_timeout=15
    ) as connection:
        row = connection.execute(
            "select metadata->>'user_id' from assistant where assistant_id = %s",
            (assistant_id,),
        ).fetchone()
    if row is None or not row[0]:
        raise SystemExit(f"No avatar with assistant_id {assistant_id}")
    async with AsyncPostgresStore.from_conn_string(
        global_context.async_postgres_store_uri,
        index=IndexConfig(
            dims=640,
            embed="huggingface:" + global_context.embedding_model,
            fields=["document.kwargs.page_content"],
        ),
    ) as store:
        await write_conversation_behaviour_profile(
            store, row[0], assistant_id, profile=profile, section_text=section
        )
    print(f"Stored the conversation behaviour profile on avatar {assistant_id}")


async def build_profile(arguments: argparse.Namespace) -> int:
    global_context = GlobalContext()
    corpus_directory = os.path.join(
        REPOSITORY_ROOT, "data", "conversation_corpus", arguments.corpus_name
    )
    person_name = read_split_manifest(corpus_directory)["avatar_name"]
    episodes = read_conversation_episodes(corpus_directory, split=TRAIN_SPLIT)
    episodes_by_id = {episode.episode_id: episode for episode in episodes}
    contexts = sample_replay_contexts(episodes, count=arguments.train_turns, seed=arguments.seed)
    cache = EvaluationCallCache(
        os.path.join(corpus_directory, "labelling_call_cache.sqlite"),
        budget_usd=arguments.budget_usd,
    )
    labelling_model, labelling_model_name = build_labelling_model(global_context)
    pairs = [
        (
            episodes_by_id[context.episode_id].turns[context.turn_index - 1].text,
            episodes_by_id[context.episode_id].turns[context.turn_index].text,
        )
        for context in contexts
    ]
    labels = await label_conversation_acts(
        [act_labelling_item(partner_text, host_text) for partner_text, host_text in pairs],
        cache=cache,
        labelling_model=labelling_model,
        model_name=labelling_model_name,
        context=global_context,
    )
    labelled_turns = [
        LabelledRealTurn(
            partner_turn_type=partner_turn_type(partner_text),
            conversation_act=label,
            text=host_text,
        )
        for (partner_text, host_text), label in zip(pairs, labels, strict=True)
        if label is not None
    ]
    profile = build_behaviour_profile(labelled_turns)
    section = render_behaviour_profile(profile, person_name=person_name)
    outputs = {
        "behaviour_profile.json": json.dumps(profile, indent=2),
        "behaviour_profile_section.txt": section,
        "behaviour_profile_variant.json": json.dumps(
            {
                "name": "behaviour_profile",
                "appended_role_sections": {BEHAVIOUR_PROFILE_SECTION_TITLE: section},
            },
            indent=2,
        ),
        "behaviour_profile_base_model_variant.json": json.dumps(
            {
                "name": "base_model_with_behaviour_profile",
                "uses_avatar_prompt": False,
                "appended_role_sections": {BEHAVIOUR_PROFILE_SECTION_TITLE: section},
            },
            indent=2,
        ),
    }
    for file_name, content in outputs.items():
        with open(os.path.join(corpus_directory, file_name), "w", encoding="utf-8") as output_file:
            output_file.write(content)
    print(section)
    if arguments.assistant_id:
        await store_profile(arguments.assistant_id, profile, section, global_context)
    print(f"\nLabelled turns: {len(labelled_turns)}; ledger: {cache.ledger()}")
    cache.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(build_profile(parse_arguments())))
