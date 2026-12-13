"""Export conversations as JSON straight from Postgres, without LangSmith.

A development tool: reads the thread checkpoint, the ``thread`` table, the
``store`` table and ``api_metrics``; makes no model call and writes nothing to
the database.

List the conversations of an avatar (writes no file):

    docker exec anubis-langgraph-api-dev-1 python scripts/export_conversation_traces.py \
        --assistant-id <assistant id> --list

Export one conversation, or every conversation of an avatar:

    docker exec anubis-langgraph-api-dev-1 python scripts/export_conversation_traces.py \
        --thread-id <thread id>
    docker exec anubis-langgraph-api-dev-1 python scripts/export_conversation_traces.py \
        --assistant-id <assistant id> --since 2026-12-01 --jsonl

Output: ``data/conversation_exports/<assistant id>/<thread id>.json`` and, with
``--jsonl``, ``data/conversation_exports/<assistant id>/turns.jsonl`` (one line
per answered turn, the evaluation input). ``--stdout`` prints the JSON instead
of writing files, which is how a conversation of the production database
reaches the local machine (run on the EC2 instance; see DEPLOY.md).

The database is ``ASYNC_POSTGRES_STORE_URI`` of the environment unless
``--postgres-uri`` names another database.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from typing import Any

# An export must never consume LangSmith traces. Set before any LangChain
# import reads the environment.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPOSITORY_ROOT)

from src.anubis.utils.evaluation.conversation_trace_export import (  # noqa: E402
    API_METRICS_OF_THREAD_SQL,
    STORE_RECORDS_SQL,
    THREAD_BY_ID_SQL,
    THREADS_OF_AVATAR_SQL,
    build_conversation_trace,
    store_record_query_parameters,
    thread_list_line,
    thread_metadata_filter,
    thread_view,
    turn_lines,
)

DEFAULT_OUTPUT_DIRECTORY = os.path.join(REPOSITORY_ROOT, "data", "conversation_exports")
EARLIEST_PERIOD_START = datetime(2000, 1, 1, tzinfo=UTC)
LATEST_PERIOD_END = datetime(2200, 1, 1, tzinfo=UTC)


def parse_arguments() -> argparse.Namespace:
    """Read the command line; --thread-id or --assistant-id is required."""
    argument_parser = argparse.ArgumentParser(
        description="Export conversations as JSON from Postgres (no LangSmith)."
    )
    argument_parser.add_argument(
        "--thread-id",
        action="append",
        default=[],
        help="A conversation to export. Repeat for several conversations.",
    )
    argument_parser.add_argument(
        "--assistant-id", help="Export the conversations of one avatar."
    )
    argument_parser.add_argument(
        "--user-id",
        help="With --assistant-id: only the conversations of one person.",
    )
    argument_parser.add_argument(
        "--since", help="With --assistant-id: changed at or after this ISO date."
    )
    argument_parser.add_argument(
        "--until", help="With --assistant-id: created before this ISO date."
    )
    argument_parser.add_argument(
        "--limit", type=int, default=50, help="With --assistant-id: newest N threads."
    )
    argument_parser.add_argument(
        "--list",
        action="store_true",
        help="Print one line per conversation and write no file.",
    )
    argument_parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print the JSON (a list of conversations) instead of writing files.",
    )
    argument_parser.add_argument(
        "--jsonl",
        action="store_true",
        help="Also write turns.jsonl, one line per answered turn.",
    )
    argument_parser.add_argument(
        "--no-store",
        action="store_true",
        help="Leave out the store records about the person of the conversation.",
    )
    argument_parser.add_argument(
        "--include-avatar-content",
        action="store_true",
        help="Export the identity, quote, document and analysis rows as well.",
    )
    argument_parser.add_argument(
        "--keep-inline-media",
        action="store_true",
        help="Keep inline images and audio (data: addresses) in the export.",
    )
    argument_parser.add_argument("--output-directory", default=DEFAULT_OUTPUT_DIRECTORY)
    argument_parser.add_argument(
        "--postgres-uri",
        help="Database to read. Default: ASYNC_POSTGRES_STORE_URI.",
    )
    arguments = argument_parser.parse_args()
    if not arguments.thread_id and not arguments.assistant_id:
        argument_parser.error("Give --thread-id or --assistant-id.")
    return arguments


def parse_period_boundary(iso_text: str | None, default_boundary: datetime) -> datetime:
    """Return the ISO date or datetime as an aware datetime (UTC when no zone is given)."""
    if not iso_text:
        return default_boundary
    boundary = datetime.fromisoformat(iso_text)
    if boundary.tzinfo is None:
        boundary = boundary.replace(tzinfo=UTC)
    return boundary


def postgres_uri_of(arguments: argparse.Namespace) -> str:
    """Return --postgres-uri, or ASYNC_POSTGRES_STORE_URI of the environment."""
    if arguments.postgres_uri:
        return str(arguments.postgres_uri)
    from src.anubis.utils.context import GlobalContext

    postgres_uri = str(GlobalContext().async_postgres_store_uri or "")
    if not postgres_uri:
        raise SystemExit("ASYNC_POSTGRES_STORE_URI is empty; pass --postgres-uri.")
    return postgres_uri


async def fetch_rows(
    connection: Any, sql_text: str, parameters: dict[str, Any]
) -> list[dict[str, Any]]:
    """Run one SELECT and return the rows as dicts."""
    async with connection.cursor() as cursor:
        await cursor.execute(sql_text, parameters)
        return list(await cursor.fetchall())


async def select_thread_rows(
    connection: Any, arguments: argparse.Namespace
) -> list[dict[str, Any]]:
    """Return the ``thread`` rows the arguments name, newest first."""
    thread_rows: list[dict[str, Any]] = []
    for thread_id in arguments.thread_id:
        rows_of_thread = await fetch_rows(
            connection, THREAD_BY_ID_SQL, {"thread_id": thread_id}
        )
        if not rows_of_thread:
            print(f"No thread {thread_id} in the database.", file=sys.stderr)
        thread_rows.extend(rows_of_thread)
    if arguments.assistant_id:
        thread_rows.extend(
            await fetch_rows(
                connection,
                THREADS_OF_AVATAR_SQL,
                {
                    "metadata_filter": thread_metadata_filter(
                        arguments.assistant_id, arguments.user_id
                    ),
                    "period_start": parse_period_boundary(
                        arguments.since, EARLIEST_PERIOD_START
                    ),
                    "period_end": parse_period_boundary(
                        arguments.until, LATEST_PERIOD_END
                    ),
                    "maximum_threads": arguments.limit,
                },
            )
        )
    return thread_rows


async def read_checkpoint_values(
    checkpointer: Any, thread_id: str
) -> dict[str, Any] | None:
    """Return the channel values of the newest checkpoint of the thread, or None."""
    checkpoint_tuple = await checkpointer.aget_tuple(
        {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    )
    if checkpoint_tuple is None:
        return None
    return dict(checkpoint_tuple.checkpoint.get("channel_values") or {})


async def export_conversations(arguments: argparse.Namespace) -> int:
    """Read the named conversations from Postgres and list, print or write the conversations."""
    import psycopg
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row

    postgres_uri = postgres_uri_of(arguments)
    conversation_traces: list[dict[str, Any]] = []
    async with (
        await psycopg.AsyncConnection.connect(
            postgres_uri, autocommit=True, row_factory=dict_row
        ) as connection,
        AsyncPostgresSaver.from_conn_string(postgres_uri) as checkpointer,
    ):
        # The session is read-only, so no statement of the export can write.
        await connection.execute("SET default_transaction_read_only = on")
        thread_rows = await select_thread_rows(connection, arguments)
        for thread_row in thread_rows:
            thread = thread_view(thread_row)
            thread_id = thread["thread_id"]
            try:
                checkpoint_values = await read_checkpoint_values(
                    checkpointer, thread_id
                )
            except Exception as checkpoint_error:  # noqa: BLE001 - one unreadable thread never ends the export
                print(
                    f"Could not read the checkpoint of thread {thread_id}: {checkpoint_error}",
                    file=sys.stderr,
                )
                checkpoint_values = None
            if arguments.list:
                message_count = (
                    None
                    if checkpoint_values is None
                    else len(checkpoint_values.get("messages") or [])
                )
                print(thread_list_line(thread_row, message_count))
                continue
            store_rows = None
            if (
                not arguments.no_store
                and thread.get("user_id")
                and thread.get("assistant_id")
            ):
                store_rows = await fetch_rows(
                    connection,
                    STORE_RECORDS_SQL,
                    store_record_query_parameters(
                        str(thread["user_id"]), str(thread["assistant_id"])
                    ),
                )
            try:
                api_metrics_rows = await fetch_rows(
                    connection, API_METRICS_OF_THREAD_SQL, {"thread_id": thread_id}
                )
            except Exception as api_metrics_error:  # noqa: BLE001 - the export stands without the metered calls
                print(
                    f"Could not read api_metrics of thread {thread_id}: {api_metrics_error}",
                    file=sys.stderr,
                )
                api_metrics_rows = []
            conversation_traces.append(
                build_conversation_trace(
                    thread_row,
                    checkpoint_values,
                    store_rows,
                    api_metrics_rows,
                    include_avatar_content=arguments.include_avatar_content,
                    keep_inline_media=arguments.keep_inline_media,
                )
            )
    if arguments.list:
        return 0
    if arguments.stdout:
        json.dump(conversation_traces, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 0
    written_turn_lines: dict[str, list[dict[str, Any]]] = {}
    for conversation_trace in conversation_traces:
        thread = conversation_trace["thread"]
        avatar_directory = os.path.join(
            arguments.output_directory,
            str(thread.get("assistant_id") or "unknown_avatar"),
        )
        os.makedirs(avatar_directory, exist_ok=True)
        conversation_path = os.path.join(
            avatar_directory, f"{thread['thread_id']}.json"
        )
        with open(conversation_path, "w", encoding="utf-8") as conversation_file:
            json.dump(
                conversation_trace, conversation_file, ensure_ascii=False, indent=2
            )
        print(
            f"{conversation_path}  ({len(conversation_trace['turns'])} turns, "
            f"{conversation_trace['message_count']} messages)"
        )
        written_turn_lines.setdefault(avatar_directory, []).extend(
            turn_lines(conversation_trace)
        )
    if arguments.jsonl:
        for avatar_directory, lines in written_turn_lines.items():
            turns_path = os.path.join(avatar_directory, "turns.jsonl")
            with open(turns_path, "w", encoding="utf-8") as turns_file:
                for line in lines:
                    turns_file.write(json.dumps(line, ensure_ascii=False) + "\n")
            print(f"{turns_path}  ({len(lines)} answered turns)")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(export_conversations(parse_arguments())))
