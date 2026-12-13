"""Conversation trace export: database rows in, one JSON document a conversation out."""

import json
from datetime import UTC, datetime

from src.anubis.utils.evaluation.conversation_trace_export import (
    build_conversation_trace,
    escape_like_pattern,
    group_messages_into_turns,
    group_store_records,
    message_view,
    pair_tool_calls,
    store_record_query_parameters,
    thread_metadata_filter,
    turn_lines,
)

USER_ID = "auth0|person_1"
ASSISTANT_ID = "246c3f9b-4235-4275-afc0-7f649ed8b361"


class FakeMessage:
    """A checkpointed message as an object, the way the checkpoint deserializes messages."""

    def __init__(self, **fields):
        for field_name, field_content in fields.items():
            setattr(self, field_name, field_content)


def thread_row():
    return {
        "thread_id": "thread-1",
        "metadata": {
            "thread_metadata": {
                "user_id": USER_ID,
                "assistant_id": ASSISTANT_ID,
                "conversation_title": "Psalms",
            }
        },
        "created_at": datetime(2026, 12, 12, 9, 0, tzinfo=UTC),
        "updated_at": datetime(2026, 12, 12, 9, 5, tzinfo=UTC),
        "state_updated_at": None,
    }


def conversation_messages():
    return [
        FakeMessage(id="human-1", type="human", content="I am a software engineer."),
        FakeMessage(
            id="reply-1",
            type="ai",
            content="Then Proverbs 16:3 is for your work.",
            response_metadata={"request_id": "request-1", "model_name": "luna"},
            usage_metadata={"total_tokens": 120},
        ),
        {
            "id": "human-2",
            "type": "human",
            "content": [{"type": "text", "text": "[webcam] a desk"}],
            "additional_kwargs": {"hidden": True, "kind": "ambient_observation"},
        },
        FakeMessage(id="human-3", type="human", content="What do you know about me?"),
        FakeMessage(id="reply-3", type="ai", content="You write software."),
    ]


def internal_thoughts():
    return [
        FakeMessage(
            id="thought-1",
            type="ai",
            content="",
            tool_calls=[
                {
                    "id": "call-1",
                    "name": "learn_information_about_the_user",
                    "args": {"user_fact": "I am a software engineer."},
                }
            ],
        ),
        FakeMessage(
            id="tool-1",
            type="tool",
            name="learn_information_about_the_user",
            tool_call_id="call-1",
            content="stored",
            status="success",
        ),
        FakeMessage(
            id="reply-1", type="ai", content="Then Proverbs 16:3 is for your work."
        ),
        FakeMessage(id="reply-3", type="ai", content="You write software."),
        FakeMessage(id="thought-orphan", type="ai", content="unfinished"),
    ]


def test_messages_are_grouped_into_one_turn_per_human_message():
    message_views = [message_view(message) for message in conversation_messages()]
    turns, unassigned_internal_thoughts = group_messages_into_turns(message_views)
    assert [turn["turn_index"] for turn in turns] == [0, 1, 2]
    assert turns[0]["human_text"] == "I am a software engineer."
    assert turns[0]["reply_text"] == "Then Proverbs 16:3 is for your work."
    assert turns[0]["response_metadata"]["request_id"] == "request-1"
    assert turns[2]["reply_text"] == "You write software."
    assert unassigned_internal_thoughts == []


def test_a_hidden_ambient_observation_is_kept_and_flagged():
    message_views = [message_view(message) for message in conversation_messages()]
    turns, _ = group_messages_into_turns(message_views)
    assert turns[1]["hidden"] is True
    assert turns[1]["kind"] == "ambient_observation"
    assert turns[1]["human_text"] == "[webcam] a desk"
    assert turns[1]["reply_text"] == ""
    assert turns[0]["hidden"] is False


def test_the_tool_loop_of_internal_thoughts_joins_the_turn_of_the_reply():
    message_views = [message_view(message) for message in conversation_messages()]
    internal_thought_views = [message_view(message) for message in internal_thoughts()]
    turns, unassigned_internal_thoughts = group_messages_into_turns(
        message_views, internal_thought_views
    )
    assert turns[0]["tool_calls"] == [
        {
            "tool_call_id": "call-1",
            "name": "learn_information_about_the_user",
            "arguments": {"user_fact": "I am a software engineer."},
            "result": "stored",
            "result_status": "success",
        }
    ]
    assert turns[2]["tool_calls"] == []
    assert [thought["id"] for thought in unassigned_internal_thoughts] == [
        "thought-orphan"
    ]


def test_a_tool_call_without_a_result_and_a_result_without_a_call_are_both_listed():
    paired_tool_calls = pair_tool_calls(
        [
            {
                "type": "ai",
                "tool_calls": [{"id": "call-open", "name": "look_now", "args": {}}],
            },
            {
                "type": "tool",
                "tool_call_id": "call-lost",
                "name": "stop_sharing",
                "content": "ok",
            },
        ]
    )
    assert paired_tool_calls[0]["name"] == "look_now"
    assert paired_tool_calls[0]["result"] is None
    assert paired_tool_calls[1]["name"] == "stop_sharing"
    assert paired_tool_calls[1]["arguments"] is None
    assert paired_tool_calls[1]["result"] == "ok"


def test_inline_media_is_replaced_by_a_note_unless_kept():
    image_address = "data:image/jpeg;base64," + "A" * 5000
    image_message = {
        "id": "human-image",
        "type": "human",
        "content": [{"type": "image_url", "image_url": {"url": image_address}}],
    }
    exported_address = message_view(image_message)["content"][0]["image_url"]["url"]
    assert exported_address.startswith("<inline media image/jpeg, 5023 characters")
    kept_address = message_view(image_message, keep_inline_media=True)["content"][0][
        "image_url"
    ]["url"]
    assert kept_address == image_address


def store_rows():
    return [
        {
            "prefix": f"{ASSISTANT_ID}.{USER_ID}.identity",
            "key": "fact-1",
            "value": {
                "document": {"kwargs": {"page_content": "I am a software engineer."}}
            },
            "created_at": datetime(2026, 12, 12, 9, 1, tzinfo=UTC),
            "updated_at": datetime(2026, 12, 12, 9, 1, tzinfo=UTC),
        },
        {
            "prefix": f"{USER_ID}.{ASSISTANT_ID}.memory",
            "key": "memory-1",
            "value": json.dumps(
                {"document": {"kwargs": {"page_content": "Asked about Proverbs."}}}
            ),
            "created_at": None,
            "updated_at": None,
        },
        {
            "prefix": f"{USER_ID}.{ASSISTANT_ID}.quote",
            "key": "quote-1",
            "value": {"document": {"kwargs": {"page_content": "In the beginning"}}},
            "created_at": None,
            "updated_at": None,
        },
    ]


def test_store_records_are_grouped_by_namespace_and_user_facts_are_named():
    grouped_records = group_store_records(store_rows(), USER_ID, ASSISTANT_ID)
    user_facts = grouped_records["user_facts (assistant_id, user_id, identity)"]
    assert user_facts["record_count"] == 1
    assert user_facts["records"][0]["text"] == "I am a software engineer."
    assert grouped_records["memory"]["records"][0]["text"] == "Asked about Proverbs."


def test_avatar_content_is_counted_and_left_out_unless_requested():
    grouped_records = group_store_records(store_rows(), USER_ID, ASSISTANT_ID)
    assert grouped_records["quote"]["record_count"] == 1
    assert grouped_records["quote"]["records"] == []
    assert "records_omitted" in grouped_records["quote"]
    with_avatar_content = group_store_records(
        store_rows(), USER_ID, ASSISTANT_ID, include_avatar_content=True
    )
    assert with_avatar_content["quote"]["records"][0]["text"] == "In the beginning"


def test_the_store_query_reads_both_namespace_orders_and_escapes_wildcards():
    parameters = store_record_query_parameters(USER_ID, ASSISTANT_ID)
    assert parameters["user_fact_prefix"] == f"{ASSISTANT_ID}.{USER_ID}.identity"
    assert parameters["person_and_avatar_prefix"] == f"{USER_ID}.{ASSISTANT_ID}"
    assert parameters["person_and_avatar_prefix_pattern"] == (
        f"auth0|person\\_1.{ASSISTANT_ID}.%"
    )
    assert escape_like_pattern("50%_a\\b") == "50\\%\\_a\\\\b"


def test_the_thread_filter_narrows_to_one_person_only_when_a_person_is_named():
    assert json.loads(thread_metadata_filter(ASSISTANT_ID, None)) == {
        "thread_metadata": {"assistant_id": ASSISTANT_ID}
    }
    assert json.loads(thread_metadata_filter(ASSISTANT_ID, USER_ID)) == {
        "thread_metadata": {"assistant_id": ASSISTANT_ID, "user_id": USER_ID}
    }


def test_the_conversation_document_is_json_and_carries_every_section():
    conversation_trace = build_conversation_trace(
        thread_row(),
        {
            "messages": conversation_messages(),
            "internal_thoughts": internal_thoughts(),
            "system_message": [
                FakeMessage(id="system-1", type="system", content="=== ROLE === Bible")
            ],
        },
        store_rows(),
        [
            {
                "created_at": datetime(2026, 12, 12, 9, 1, tzinfo=UTC),
                "inference_type": "text",
            }
        ],
    )
    exported_document = json.loads(json.dumps(conversation_trace))
    assert exported_document["thread"]["thread_id"] == "thread-1"
    assert exported_document["thread"]["conversation_title"] == "Psalms"
    assert exported_document["thread"]["created_at"] == "2026-12-12T09:00:00+00:00"
    assert exported_document["message_count"] == 5
    assert len(exported_document["turns"]) == 3
    assert exported_document["latest_system_message"] == "=== ROLE === Bible"
    assert exported_document["api_metrics"][0]["inference_type"] == "text"
    assert "memory" in exported_document["store_records"]


def test_a_thread_without_a_checkpoint_exports_with_no_turns_and_no_store_section():
    conversation_trace = build_conversation_trace(thread_row(), None)
    assert conversation_trace["turns"] == []
    assert conversation_trace["latest_system_message"] is None
    assert "store_records" not in conversation_trace


def test_turn_lines_hold_answered_turns_with_visible_history_only():
    conversation_trace = build_conversation_trace(
        thread_row(),
        {"messages": conversation_messages(), "internal_thoughts": internal_thoughts()},
    )
    lines = turn_lines(conversation_trace)
    assert [line["turn_index"] for line in lines] == [0, 2]
    assert lines[0]["history"] == []
    assert lines[0]["tool_calls"][0]["name"] == "learn_information_about_the_user"
    assert lines[1]["history"] == [
        {"role": "user", "text": "I am a software engineer."},
        {"role": "assistant", "text": "Then Proverbs 16:3 is for your work."},
    ]
    assert lines[1]["reply_text"] == "You write software."
