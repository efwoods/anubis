"""Conversation trace export: one conversation as JSON, read from Postgres alone.

A development tool. LangSmith is not involved: the export reads the thread
checkpoint (messages, tool calls, the newest system prompt), the LangGraph
``thread`` table, the ``store`` table and the ``api_metrics`` table, and makes
no model call and no write.

What one exported conversation holds:

- ``thread``: the identifiers, title and times of the conversation.
- ``turns``: the messages grouped by human turn. Each turn carries the human
  message (a hidden ambient observation is included and flagged), the tool
  calls of the turn paired with the tool results, the reply, and the
  ``response_metadata`` of the reply.
- ``latest_system_message``: the system prompt in the checkpoint. Postgres
  keeps the system prompt of the newest turn only; the system prompt of an
  earlier turn exists nowhere in the database.
- ``store_records``: what the avatar holds about the person of the
  conversation, grouped by store namespace, so "where is a learned fact
  stored" is answered by reading the export.
- ``api_metrics``: the metered model calls of the thread.

Everything in this module is a pure function over plain values, so the unit
tests need no database. ``scripts/export_conversation_traces.py`` owns the
connections.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

CONVERSATION_TRACE_FORMAT_VERSION = 1

# Store namespaces under ``(user_id, assistant_id)`` that hold the content of
# the avatar (thousands of rows for an avatar the person created), not what the
# avatar learned about the person. The export counts the rows of an avatar
# content namespace and leaves the rows out unless avatar content is requested.
AVATAR_CONTENT_NAMESPACE_LABELS = frozenset(
    {"identity", "quote", "document", "analysis"}
)

# A ``data:`` address longer than DATA_ADDRESS_KEPT_CHARACTERS is an inline
# image or audio clip. The export keeps the media type and the length and drops
# the payload, so one webcam still does not make a conversation file megabytes
# long.
DATA_ADDRESS_KEPT_CHARACTERS = 200

MESSAGE_FIELDS = (
    "id",
    "type",
    "name",
    "content",
    "tool_calls",
    "tool_call_id",
    "status",
    "additional_kwargs",
    "response_metadata",
    "usage_metadata",
)

HUMAN_MESSAGE_TYPES = frozenset({"human", "user"})
AVATAR_MESSAGE_TYPES = frozenset({"ai", "assistant"})
TOOL_MESSAGE_TYPES = frozenset({"tool"})

THREADS_OF_AVATAR_SQL = """
SELECT thread_id::text, metadata, created_at, updated_at, state_updated_at
FROM thread
WHERE metadata @> %(metadata_filter)s::jsonb
  AND GREATEST(updated_at, state_updated_at) >= %(period_start)s
  AND created_at < %(period_end)s
ORDER BY GREATEST(updated_at, state_updated_at) DESC
LIMIT %(maximum_threads)s
"""

THREAD_BY_ID_SQL = """
SELECT thread_id::text, metadata, created_at, updated_at, state_updated_at
FROM thread
WHERE thread_id::text = %(thread_id)s
"""

STORE_RECORDS_SQL = """
SELECT prefix, key, value, created_at, updated_at
FROM store
WHERE prefix = %(user_fact_prefix)s
   OR prefix = %(person_and_avatar_prefix)s
   OR prefix LIKE %(person_and_avatar_prefix_pattern)s ESCAPE '\\'
ORDER BY prefix, updated_at DESC
"""

API_METRICS_OF_THREAD_SQL = """
SELECT created_at, inference_type, model_name, prompt_tokens, completion_tokens,
       total_tokens, cached_prompt_tokens, cost_usd, latency_ms
FROM api_metrics
WHERE thread_id = %(thread_id)s
ORDER BY created_at
"""


def thread_metadata_filter(assistant_id: str, user_id: str | None) -> str:
    """Return the JSON ``metadata @>`` filter for the threads of one avatar.

    ``user_id`` narrows the filter to the conversations of one person; None
    keeps the conversations of every person with the avatar.
    """
    thread_metadata: dict[str, str] = {"assistant_id": assistant_id}
    if user_id:
        thread_metadata["user_id"] = user_id
    return json.dumps({"thread_metadata": thread_metadata})


def escape_like_pattern(text: str) -> str:
    """Escape the LIKE wildcards of ``text`` so ``text`` matches only as written."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def store_record_query_parameters(user_id: str, assistant_id: str) -> dict[str, str]:
    """Return the parameters of STORE_RECORDS_SQL for one person and one avatar.

    The LangGraph Postgres store keeps a namespace as the namespace segments
    joined by a period in the ``prefix`` column. ``learn_information_about_the_user``
    writes to ``(assistant_id, user_id, "identity")``; every other record about
    the person is under ``(user_id, assistant_id, ...)``.
    """
    person_and_avatar_prefix = f"{user_id}.{assistant_id}"
    return {
        "user_fact_prefix": f"{assistant_id}.{user_id}.identity",
        "person_and_avatar_prefix": person_and_avatar_prefix,
        "person_and_avatar_prefix_pattern": escape_like_pattern(
            person_and_avatar_prefix
        )
        + ".%",
    }


def json_safe(plain_value: Any) -> Any:
    """Return ``plain_value`` with every non-JSON member turned into text."""
    if plain_value is None or isinstance(plain_value, (str, int, float, bool)):
        return plain_value
    if isinstance(plain_value, datetime):
        return plain_value.isoformat()
    if isinstance(plain_value, dict):
        return {str(key): json_safe(member) for key, member in plain_value.items()}
    if isinstance(plain_value, (list, tuple, set, frozenset)):
        return [json_safe(member) for member in plain_value]
    model_dump = getattr(plain_value, "model_dump", None)
    if callable(model_dump):
        try:
            return json_safe(model_dump())
        except Exception:  # noqa: BLE001 - an unreadable member becomes text
            return str(plain_value)
    return str(plain_value)


def without_inline_media(plain_value: Any) -> Any:
    """Return ``plain_value`` with every long ``data:`` address replaced by a short note."""
    if isinstance(plain_value, str):
        if (
            plain_value.startswith("data:")
            and len(plain_value) > DATA_ADDRESS_KEPT_CHARACTERS
        ):
            media_type = plain_value[5:].split(";", 1)[0].split(",", 1)[0]
            return f"<inline media {media_type or 'unknown'}, {len(plain_value)} characters, not exported>"
        return plain_value
    if isinstance(plain_value, dict):
        return {
            key: without_inline_media(member) for key, member in plain_value.items()
        }
    if isinstance(plain_value, list):
        return [without_inline_media(member) for member in plain_value]
    return plain_value


def message_view(message: Any, keep_inline_media: bool = False) -> dict[str, Any]:
    """Return one checkpointed message (an object or a dict) as a plain JSON dict."""

    def message_field(field_name: str) -> Any:
        if isinstance(message, dict):
            return message.get(field_name)
        return getattr(message, field_name, None)

    view: dict[str, Any] = {}
    for field_name in MESSAGE_FIELDS:
        field_content = json_safe(message_field(field_name))
        if field_content in (None, "", [], {}):
            continue
        view[field_name] = field_content
    if not view.get("type") and isinstance(message, dict) and message.get("role"):
        view["type"] = str(message["role"])
    if keep_inline_media:
        return view
    return without_inline_media(view)


def message_text(message_view_dict: dict[str, Any]) -> str:
    """Return the text of a message view; text blocks of a block list are joined."""
    content = message_view_dict.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for content_block in content:
            if isinstance(content_block, str):
                text_parts.append(content_block)
            elif isinstance(content_block, dict) and isinstance(
                content_block.get("text"), str
            ):
                text_parts.append(content_block["text"])
        return "\n".join(text_parts)
    return ""


def pair_tool_calls(message_views: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return each tool call of ``message_views`` with the tool result that answers the call.

    A tool call with no tool result (a turn stopped mid-call) keeps
    ``result`` None. A tool result with no tool call is listed with ``name``
    from the tool message and ``arguments`` None, so nothing is dropped.
    """
    tool_results_by_call_id: dict[str, dict[str, Any]] = {}
    for message_view_dict in message_views:
        if message_view_dict.get("type") in TOOL_MESSAGE_TYPES:
            tool_call_id = str(message_view_dict.get("tool_call_id") or "")
            if tool_call_id:
                tool_results_by_call_id[tool_call_id] = message_view_dict
    paired_tool_calls: list[dict[str, Any]] = []
    answered_call_ids: set[str] = set()
    for message_view_dict in message_views:
        for tool_call in message_view_dict.get("tool_calls") or []:
            if not isinstance(tool_call, dict):
                continue
            tool_call_id = str(tool_call.get("id") or "")
            tool_result = tool_results_by_call_id.get(tool_call_id)
            if tool_result is not None:
                answered_call_ids.add(tool_call_id)
            paired_tool_calls.append(
                {
                    "tool_call_id": tool_call_id or None,
                    "name": tool_call.get("name"),
                    "arguments": tool_call.get("args"),
                    "result": message_text(tool_result) if tool_result else None,
                    "result_status": (tool_result or {}).get("status"),
                }
            )
    for tool_call_id, tool_result in tool_results_by_call_id.items():
        if tool_call_id in answered_call_ids:
            continue
        paired_tool_calls.append(
            {
                "tool_call_id": tool_call_id,
                "name": tool_result.get("name"),
                "arguments": None,
                "result": message_text(tool_result),
                "result_status": tool_result.get("status"),
            }
        )
    return paired_tool_calls


def is_final_reply(message_view_dict: dict[str, Any]) -> bool:
    """Return True for an avatar message that makes no tool call."""
    return message_view_dict.get(
        "type"
    ) in AVATAR_MESSAGE_TYPES and not message_view_dict.get("tool_calls")


def internal_thoughts_by_reply_id(
    internal_thought_views: list[dict[str, Any]], reply_ids: set[str]
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Split the ``internal_thoughts`` channel into the tool loop of each reply.

    The ``think`` node appends the tool loop of one turn followed by the final
    reply of the turn, so a message whose id is the id of a reply in
    ``messages`` closes the tool loop of that reply. Returns the tool loops
    keyed by reply id and the internal thoughts that no reply closed.
    """
    tool_loops: dict[str, list[dict[str, Any]]] = {}
    open_tool_loop: list[dict[str, Any]] = []
    for internal_thought_view in internal_thought_views:
        internal_thought_id = str(internal_thought_view.get("id") or "")
        if internal_thought_id and internal_thought_id in reply_ids:
            tool_loops.setdefault(internal_thought_id, []).extend(open_tool_loop)
            open_tool_loop = []
            continue
        open_tool_loop.append(internal_thought_view)
    return tool_loops, open_tool_loop


def group_messages_into_turns(
    message_views: list[dict[str, Any]],
    internal_thought_views: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group the messages of a thread into turns, one turn per human message.

    Returns the turns and the internal thoughts that belong to no turn. A
    message before the first human message (an avatar greeting) forms a turn
    with ``human_message`` None.
    """
    turns: list[dict[str, Any]] = []

    def start_turn(human_message: dict[str, Any] | None) -> dict[str, Any]:
        human_kwargs = (human_message or {}).get("additional_kwargs") or {}
        turn = {
            "turn_index": len(turns),
            "human_message": human_message,
            "hidden": bool(human_kwargs.get("hidden")),
            "kind": human_kwargs.get("kind"),
            "messages_after_human_message": [],
        }
        turns.append(turn)
        return turn

    open_turn: dict[str, Any] | None = None
    for message_view_dict in message_views:
        if message_view_dict.get("type") in HUMAN_MESSAGE_TYPES:
            open_turn = start_turn(message_view_dict)
            continue
        if open_turn is None:
            open_turn = start_turn(None)
        open_turn["messages_after_human_message"].append(message_view_dict)

    reply_ids = {
        str(message_view_dict.get("id"))
        for message_view_dict in message_views
        if is_final_reply(message_view_dict) and message_view_dict.get("id")
    }
    tool_loops, unassigned_internal_thoughts = internal_thoughts_by_reply_id(
        internal_thought_views or [], reply_ids
    )

    for turn in turns:
        later_messages = turn.pop("messages_after_human_message")
        replies = [
            later_message
            for later_message in later_messages
            if is_final_reply(later_message)
        ]
        tool_loop_messages = [
            later_message
            for later_message in later_messages
            if not is_final_reply(later_message)
        ]
        known_message_ids = {
            str(later_message.get("id")) for later_message in later_messages
        }
        for reply in replies:
            for internal_thought_view in tool_loops.get(str(reply.get("id")), []):
                if str(internal_thought_view.get("id")) not in known_message_ids:
                    tool_loop_messages.append(internal_thought_view)
        final_reply = replies[-1] if replies else None
        turn["tool_calls"] = pair_tool_calls(tool_loop_messages)
        turn["tool_loop_messages"] = tool_loop_messages
        turn["replies"] = replies
        turn["human_text"] = message_text(turn["human_message"] or {})
        turn["reply_text"] = message_text(final_reply or {})
        turn["response_metadata"] = (final_reply or {}).get("response_metadata") or {}
        turn["usage_metadata"] = (final_reply or {}).get("usage_metadata") or {}
    return turns, unassigned_internal_thoughts


def namespace_label(prefix: str, user_id: str, assistant_id: str) -> str:
    """Return a readable label for a store ``prefix`` of one person and one avatar."""
    if prefix == f"{assistant_id}.{user_id}.identity":
        return "user_facts (assistant_id, user_id, identity)"
    person_and_avatar_prefix = f"{user_id}.{assistant_id}"
    if prefix == person_and_avatar_prefix:
        return "(user_id, assistant_id)"
    if prefix.startswith(person_and_avatar_prefix + "."):
        return prefix[len(person_and_avatar_prefix) + 1 :]
    return prefix


def store_record_view(store_row: dict[str, Any]) -> dict[str, Any]:
    """Return one ``store`` row as a plain dict with the text of the row lifted out."""
    stored_value = store_row.get("value")
    if isinstance(stored_value, str):
        try:
            stored_value = json.loads(stored_value)
        except ValueError:
            pass
    text = None
    if isinstance(stored_value, dict):
        document = stored_value.get("document")
        document_kwargs = document.get("kwargs") if isinstance(document, dict) else None
        if isinstance(document_kwargs, dict):
            text = document_kwargs.get("page_content")
    return {
        "key": store_row.get("key"),
        "text": text,
        "value": json_safe(stored_value),
        "created_at": json_safe(store_row.get("created_at")),
        "updated_at": json_safe(store_row.get("updated_at")),
    }


def group_store_records(
    store_rows: list[dict[str, Any]],
    user_id: str,
    assistant_id: str,
    include_avatar_content: bool = False,
) -> dict[str, dict[str, Any]]:
    """Group ``store`` rows by namespace label, with a row count per namespace.

    The rows of an avatar content namespace (AVATAR_CONTENT_NAMESPACE_LABELS)
    are counted and left out unless ``include_avatar_content`` is True.
    """
    grouped_records: dict[str, dict[str, Any]] = {}
    for store_row in store_rows:
        prefix = str(store_row.get("prefix") or "")
        label = namespace_label(prefix, user_id, assistant_id)
        namespace_group = grouped_records.setdefault(
            label, {"prefix": prefix, "record_count": 0, "records": []}
        )
        namespace_group["record_count"] += 1
        if label in AVATAR_CONTENT_NAMESPACE_LABELS and not include_avatar_content:
            namespace_group["records_omitted"] = (
                "avatar content; pass --include-avatar-content to export the rows"
            )
            continue
        namespace_group["records"].append(store_record_view(store_row))
    return grouped_records


def thread_view(thread_row: dict[str, Any]) -> dict[str, Any]:
    """Return the identifiers, title and times of one ``thread`` table row."""
    metadata = thread_row.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            metadata = {}
    thread_metadata = metadata.get("thread_metadata") or {}
    return {
        "thread_id": str(thread_row.get("thread_id") or ""),
        "assistant_id": thread_metadata.get("assistant_id"),
        "user_id": thread_metadata.get("user_id"),
        "conversation_title": thread_metadata.get("conversation_title"),
        "most_recent_message": thread_metadata.get("most_recent_message"),
        "created_at": json_safe(thread_row.get("created_at")),
        "updated_at": json_safe(thread_row.get("updated_at")),
        "state_updated_at": json_safe(thread_row.get("state_updated_at")),
    }


def build_conversation_trace(
    thread_row: dict[str, Any],
    checkpoint_values: dict[str, Any] | None,
    store_rows: list[dict[str, Any]] | None = None,
    api_metrics_rows: list[dict[str, Any]] | None = None,
    include_avatar_content: bool = False,
    keep_inline_media: bool = False,
) -> dict[str, Any]:
    """Assemble the exported document of one conversation from database rows.

    ``checkpoint_values`` is the ``channel_values`` of the newest checkpoint of
    the thread; None (a thread with no checkpoint) gives a document with no
    turns. ``store_rows`` None leaves ``store_records`` out.
    """
    checkpoint_values = checkpoint_values or {}
    thread = thread_view(thread_row)
    message_views = [
        message_view(message, keep_inline_media)
        for message in checkpoint_values.get("messages") or []
    ]
    internal_thought_views = [
        message_view(message, keep_inline_media)
        for message in checkpoint_values.get("internal_thoughts") or []
    ]
    turns, unassigned_internal_thoughts = group_messages_into_turns(
        message_views, internal_thought_views
    )
    system_message_views = [
        message_view(message, keep_inline_media)
        for message in checkpoint_values.get("system_message") or []
    ]
    conversation_trace: dict[str, Any] = {
        "format_version": CONVERSATION_TRACE_FORMAT_VERSION,
        "thread": thread,
        "message_count": len(message_views),
        "turns": turns,
        "unassigned_internal_thoughts": unassigned_internal_thoughts,
        "latest_system_message": message_text(system_message_views[-1])
        if system_message_views
        else None,
        "latest_system_message_note": (
            "Postgres keeps the system prompt of the newest turn only; the system "
            "prompt of an earlier turn is not stored."
        ),
        "recalled_memory_documents": json_safe(
            checkpoint_values.get("recalled_memory_documents") or []
        ),
        "conversation_summary_event": json_safe(
            checkpoint_values.get("conversation_summary_event")
        ),
        "api_metrics": [
            json_safe(dict(api_metrics_row))
            for api_metrics_row in api_metrics_rows or []
        ],
    }
    if store_rows is not None:
        conversation_trace["store_records"] = group_store_records(
            store_rows,
            str(thread.get("user_id") or ""),
            str(thread.get("assistant_id") or ""),
            include_avatar_content,
        )
    return conversation_trace


def turn_lines(conversation_trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one flat record per answered human turn: the evaluation input.

    A turn with no human message or no reply (an ignored ambient observation, a
    stopped turn) is left out. ``history`` holds the visible human and reply
    texts before the turn, oldest first.
    """
    thread = conversation_trace.get("thread") or {}
    lines: list[dict[str, Any]] = []
    history: list[dict[str, str]] = []
    for turn in conversation_trace.get("turns") or []:
        human_text = turn.get("human_text") or ""
        reply_text = turn.get("reply_text") or ""
        if turn.get("human_message") is not None and reply_text:
            lines.append(
                {
                    "thread_id": thread.get("thread_id"),
                    "assistant_id": thread.get("assistant_id"),
                    "user_id": thread.get("user_id"),
                    "turn_index": turn.get("turn_index"),
                    "hidden": turn.get("hidden"),
                    "kind": turn.get("kind"),
                    "history": list(history),
                    "human_text": human_text,
                    "tool_calls": turn.get("tool_calls") or [],
                    "reply_text": reply_text,
                    "response_metadata": turn.get("response_metadata") or {},
                    "usage_metadata": turn.get("usage_metadata") or {},
                }
            )
        if human_text and not turn.get("hidden"):
            history.append({"role": "user", "text": human_text})
        if reply_text:
            history.append({"role": "assistant", "text": reply_text})
    return lines


def thread_list_line(thread_row: dict[str, Any], message_count: int | None) -> str:
    """Return one line of the ``--list`` output for a thread."""
    thread = thread_view(thread_row)
    newest_time = thread.get("state_updated_at") or thread.get("updated_at") or ""
    message_count_text = "?" if message_count is None else str(message_count)
    return "\t".join(
        [
            thread["thread_id"],
            str(newest_time)[:19],
            f"{message_count_text} messages",
            str(thread.get("user_id") or ""),
            str(thread.get("conversation_title") or ""),
        ]
    )
