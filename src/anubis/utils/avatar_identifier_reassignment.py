"""Re-key one avatar from a generated assistant identifier to a chosen identifier.

Why this module exists: ``POST /create_avatar`` always generates a random
assistant identifier, and some avatars must live under a specific, previously
published identifier. Nothing else in the application can change an assistant
identifier, because the assistant identifier is not only the primary key of the
LangGraph ``assistant`` table: the assistant identifier is also a dot-separated
segment of ``store.prefix``, a ``store.key`` in a few namespaces (the research
bootstrap claim, the assistant context record), a string inside stored JSON
``store.value`` documents (document metadata ``assistant_id``), and a plain
text column in every application table listed in
``APPLICATION_TABLE_IDENTIFIER_COLUMNS``.

``reassign_avatar_identifier`` is the single definition of "move everything for
this avatar under a new identifier", the same way ``purge_avatar_data``
(``src/anubis/utils/avatar_deletion.py``) is the single definition of "delete
everything for this avatar".

Three database facts shape the sequence:

1. ``assistant_versions`` and ``cron`` reference ``assistant(assistant_id)`` and
   ``store_vectors`` references ``store(prefix, key)``, all with ``ON DELETE
   CASCADE`` and none with ``ON UPDATE CASCADE``. A plain ``UPDATE`` of a parent
   key therefore fails. The new assistant is created through the LangGraph SDK
   as a copy of the old assistant, the store rows are copied under the new
   key, the ``store_vectors`` rows are repointed at the copied store rows, and
   only then are the old store rows deleted.
2. ``store.prefix`` is the namespace tuple joined with dots, and the assistant
   identifier sits at a different position per namespace shape, so the
   assistant identifier is matched and replaced per dot-separated segment and
   never by substring.
3. A thread embeds the assistant identifier in ``thread.metadata`` and in every
   checkpoint of the thread. Re-keying a conversed-with avatar is out of scope,
   so an avatar that owns any thread, run or cron row is refused.

The LangGraph SDK calls are not part of the database transaction, so the order
is: create the new assistant, run ONE database transaction, and delete the old
assistant last. A failed transaction deletes the newly created assistant again,
which leaves the avatar exactly where the avatar started.
"""

import logging
import uuid
from typing import Any

logger = logging.getLogger(__name__)

# Application tables that carry the assistant identifier in a plain text
# column, mapped to the name of that column. Verified against every
# ``CREATE TABLE`` statement under ``src/`` and against ``information_schema``
# on 2026-12-07. A table missing from the database is skipped, because several
# of these tables are created lazily by the feature that owns the table.
APPLICATION_TABLE_IDENTIFIER_COLUMNS: dict[str, str] = {
    "afterlife_connections": "assistant_id",
    "api_metrics": "assistant_id",
    "avatar_emotion_media": "assistant_id",
    "avatar_media_jobs": "assistant_id",
    "avatar_motion_basis": "assistant_id",
    "avatar_motion_golden": "assistant_id",
    "avatar_motion_primitives": "assistant_id",
    "avatar_motion_profile": "assistant_id",
    "avatar_motion_signature": "assistant_id",
    "avatar_motion_tracks": "assistant_id",
    "avatar_reports": "assistant_id",
    "avatar_voice": "assistant_id",
    "avatar_voice_clips": "assistant_id",
    "avatar_voice_speakers": "assistant_id",
    "connected_accounts": "personal_avatar_id",
    "content_events": "personal_avatar_id",
    "content_subscriptions": "personal_avatar_id",
    "inbox_items": "assistant_id",
    "inbox_poll_state": "assistant_id",
    "inbox_preferences": "assistant_id",
    "pending_logins": "assistant_id",
    "phone_calls": "assistant_id",
    "report_schedules": "assistant_id",
    "tool_calls": "assistant_id",
    "usage_analytics_events": "assistant_id",
    "usage_analytics_screenshots": "assistant_id",
    "user_hidden_carousel_avatars": "assistant_id",
}

# LangGraph-owned tables whose rows tie an assistant to a conversation or to a
# schedule. The ``assistant_id`` column of both tables is of type ``uuid``. Any
# row for the old assistant identifier refuses the re-key: a ``run`` row means
# the avatar was conversed with, and a ``cron`` row would be removed by the
# ``ON DELETE CASCADE`` when the old assistant is deleted.
CONVERSATION_TABLE_IDENTIFIER_COLUMNS: dict[str, str] = {
    "run": "assistant_id",
    "cron": "assistant_id",
}

# ``avatar_media_jobs.state`` values that mean the durable job has not finished.
NON_TERMINAL_DURABLE_MEDIA_JOB_STATES: tuple[str, ...] = ("pending", "running")

SQL_SELECT_EXISTING_TABLE_NAMES = """
SELECT table_name
  FROM information_schema.tables
 WHERE table_schema = current_schema()
   AND table_name = ANY(%s);
"""

SQL_COUNT_ASSISTANT_ROWS = """
SELECT count(*) FROM assistant WHERE assistant_id::text = %s;
"""

# Anubis writes the assistant identifier at ``metadata.thread_metadata
# .assistant_id`` (see ``src/anubis/utils/avatar_deletion.py``); a thread
# created directly through the SDK carries ``metadata.assistant_id``.
SQL_COUNT_THREADS_FOR_ASSISTANT = """
SELECT count(*)
  FROM thread
 WHERE metadata->'thread_metadata'->>'assistant_id' = %s
    OR metadata->>'assistant_id' = %s;
"""

# True for a store row whose namespace prefix holds the assistant identifier as
# one whole dot-separated segment. The comparison trims each segment, the same
# way ``SQL_DELETE_STORE_ROWS_BY_NAMESPACE_SEGMENT`` does, because some
# ``creator_id`` rows were written with a trailing space in the segment.
SQL_STORE_PREFIX_HOLDS_SEGMENT = """EXISTS (
     SELECT 1
       FROM unnest(string_to_array(prefix, '.')) AS namespace_segment
      WHERE trim(namespace_segment) = %s
 )"""

# The namespace prefix with every segment equal to the old assistant identifier
# replaced by the new assistant identifier. Parameters: old, new.
SQL_STORE_PREFIX_WITH_SEGMENT_REPLACED = """array_to_string(
     ARRAY(
         SELECT CASE WHEN trim(namespace_segment) = %s THEN %s
                     ELSE namespace_segment END
           FROM unnest(string_to_array(prefix, '.'))
                WITH ORDINALITY AS segments(namespace_segment, segment_position)
          ORDER BY segment_position
     ),
     '.'
 )"""

# The store key, replaced only when the whole key equals the old assistant
# identifier. Parameters: old, new.
SQL_STORE_KEY_REPLACED = "CASE WHEN key = %s THEN %s ELSE key END"

# A store row moves (the primary key ``(prefix, key)`` changes) when the prefix
# holds the old assistant identifier as a segment or the key equals the old
# assistant identifier. Parameters: old, old.
SQL_STORE_ROW_MOVES = f"({SQL_STORE_PREFIX_HOLDS_SEGMENT} OR key = %s)"

SQL_COUNT_STORE_ROWS_NAMING_IDENTIFIER = f"""
SELECT count(*) FROM store WHERE {SQL_STORE_ROW_MOVES};
"""

# Step 1 of the store re-key: copy every moving store row under the new primary
# key, rewriting occurrences of the old assistant identifier inside the JSON
# value on the way. Parameters: old, new, old, new, old, new, old, old.
SQL_COPY_STORE_ROWS_UNDER_NEW_IDENTIFIER = f"""
INSERT INTO store
       (prefix, key, value, created_at, updated_at, expires_at, ttl_minutes)
SELECT {SQL_STORE_PREFIX_WITH_SEGMENT_REPLACED},
       {SQL_STORE_KEY_REPLACED},
       replace(value::text, %s, %s)::jsonb,
       created_at, updated_at, expires_at, ttl_minutes
  FROM store
 WHERE {SQL_STORE_ROW_MOVES};
"""

# Step 2: repoint the embeddings at the copied store rows. ``store_vectors``
# has the same ``prefix`` and ``key`` columns as ``store``, so the same
# expressions apply. The foreign key to ``store(prefix, key)`` is satisfied
# because step 1 already wrote the target rows. Parameters: old, new, old, new,
# old, old.
SQL_REPOINT_STORE_VECTORS_TO_NEW_IDENTIFIER = f"""
UPDATE store_vectors
   SET prefix = {SQL_STORE_PREFIX_WITH_SEGMENT_REPLACED},
       key = {SQL_STORE_KEY_REPLACED}
 WHERE {SQL_STORE_ROW_MOVES};
"""

# Step 3: delete the old store rows. No embedding still references an old store
# row after step 2, so the ``ON DELETE CASCADE`` removes nothing.
# Parameters: old, old.
SQL_DELETE_STORE_ROWS_UNDER_OLD_IDENTIFIER = f"""
DELETE FROM store WHERE {SQL_STORE_ROW_MOVES};
"""

# Step 4: store rows that only MENTION the old assistant identifier inside the
# JSON value (the ``personal_avatar_of_user`` pointer, a ``learning_pending``
# marker) keep the primary key and get the value rewritten in place.
# ``position`` is used instead of ``LIKE`` so no wildcard escaping is needed.
# Parameters: old, new, old.
SQL_REWRITE_STORE_VALUES_MENTIONING_OLD_IDENTIFIER = """
UPDATE store
   SET value = replace(value::text, %s, %s)::jsonb
 WHERE position(%s in value::text) > 0;
"""


class AvatarIdentifierReassignmentError(Exception):
    """Base class for every refusal of an avatar identifier reassignment.

    ``status_code`` is the HTTP status the route answers with.
    """

    status_code = 400


class InvalidAvatarIdentifierError(AvatarIdentifierReassignmentError):
    """The requested new assistant identifier is not a usable UUID."""

    status_code = 400


class AvatarNotFoundError(AvatarIdentifierReassignmentError):
    """No assistant exists under the old assistant identifier."""

    status_code = 404


class AvatarIdentifierConflictError(AvatarIdentifierReassignmentError):
    """The avatar or the new assistant identifier is in a state that forbids the re-key."""

    status_code = 409


def normalize_new_assistant_identifier(new_assistant_identifier: str) -> str:
    """Return the canonical lowercase UUID text, or raise ``InvalidAvatarIdentifierError``."""
    try:
        return str(uuid.UUID(str(new_assistant_identifier).strip()))
    except (ValueError, AttributeError, TypeError) as parse_error:
        raise InvalidAvatarIdentifierError(
            f"The new assistant identifier {new_assistant_identifier!r} is not a valid UUID."
        ) from parse_error


def replace_namespace_prefix_segment(
    namespace_prefix: str,
    old_assistant_identifier: str,
    new_assistant_identifier: str,
) -> str:
    """Replace whole dot-separated segments equal to the old assistant identifier.

    Python mirror of ``SQL_STORE_PREFIX_WITH_SEGMENT_REPLACED``, kept so the
    segment rule is testable without a database: a segment is replaced only
    when the whole trimmed segment equals the old assistant identifier, so a
    longer segment that merely contains the old assistant identifier is left
    untouched.
    """
    return ".".join(
        new_assistant_identifier
        if namespace_segment.strip() == old_assistant_identifier
        else namespace_segment
        for namespace_segment in namespace_prefix.split(".")
    )


def _first_column(row: Any) -> Any:
    """Return the first column of a fetched row, for tuple rows and mapping rows alike."""
    if row is None:
        return None
    if isinstance(row, dict):
        return next(iter(row.values()), None)
    return row[0]


async def _count(cursor: Any, statement: str, parameters: tuple) -> int:
    await cursor.execute(statement, parameters)
    return int(_first_column(await cursor.fetchone()) or 0)


async def _existing_table_names(cursor: Any) -> set[str]:
    """Return the inventory tables and the LangGraph tables present in the database."""
    candidate_table_names = [
        *APPLICATION_TABLE_IDENTIFIER_COLUMNS,
        *CONVERSATION_TABLE_IDENTIFIER_COLUMNS,
        "thread",
        "store",
        "store_vectors",
        "assistant",
    ]
    await cursor.execute(SQL_SELECT_EXISTING_TABLE_NAMES, (candidate_table_names,))
    return {str(_first_column(row)) for row in await cursor.fetchall()}


async def _refuse_when_avatar_was_conversed_with(
    cursor: Any, existing_table_names: set[str], old_assistant_identifier: str
) -> None:
    """Raise when a thread, run or cron row names the old assistant identifier."""
    if "thread" in existing_table_names:
        thread_count = await _count(
            cursor,
            SQL_COUNT_THREADS_FOR_ASSISTANT,
            (old_assistant_identifier, old_assistant_identifier),
        )
        if thread_count:
            raise AvatarIdentifierConflictError(
                f"Avatar {old_assistant_identifier} has {thread_count} conversation "
                "thread(s). Thread metadata and checkpoints embed the assistant "
                "identifier, so a conversed-with avatar cannot be re-keyed."
            )
    for table_name, column_name in CONVERSATION_TABLE_IDENTIFIER_COLUMNS.items():
        if table_name not in existing_table_names:
            continue
        row_count = await _count(
            cursor,
            f"SELECT count(*) FROM {table_name} WHERE {column_name}::text = %s;",
            (old_assistant_identifier,),
        )
        if row_count:
            raise AvatarIdentifierConflictError(
                f"Avatar {old_assistant_identifier} has {row_count} row(s) in the "
                f"{table_name} table, so the avatar cannot be re-keyed."
            )


async def _refuse_when_new_identifier_is_taken(
    cursor: Any, existing_table_names: set[str], new_assistant_identifier: str
) -> None:
    """Raise when the new assistant identifier already appears anywhere."""
    if "assistant" in existing_table_names and await _count(
        cursor, SQL_COUNT_ASSISTANT_ROWS, (new_assistant_identifier,)
    ):
        raise AvatarIdentifierConflictError(
            f"An assistant with identifier {new_assistant_identifier} already exists."
        )
    if "store" in existing_table_names and await _count(
        cursor,
        SQL_COUNT_STORE_ROWS_NAMING_IDENTIFIER,
        (new_assistant_identifier, new_assistant_identifier),
    ):
        raise AvatarIdentifierConflictError(
            f"Store rows already exist under identifier {new_assistant_identifier}."
        )
    identifier_columns = {
        **APPLICATION_TABLE_IDENTIFIER_COLUMNS,
        **CONVERSATION_TABLE_IDENTIFIER_COLUMNS,
    }
    for table_name, column_name in identifier_columns.items():
        if table_name not in existing_table_names:
            continue
        if await _count(
            cursor,
            f"SELECT count(*) FROM {table_name} WHERE {column_name}::text = %s;",
            (new_assistant_identifier,),
        ):
            raise AvatarIdentifierConflictError(
                f"The {table_name} table already holds rows for identifier "
                f"{new_assistant_identifier}."
            )


async def _refuse_when_durable_media_job_is_running(
    cursor: Any, existing_table_names: set[str], old_assistant_identifier: str
) -> None:
    """Raise when ``avatar_media_jobs`` holds an unfinished job for the avatar."""
    if "avatar_media_jobs" not in existing_table_names:
        return
    running_job_count = await _count(
        cursor,
        "SELECT count(*) FROM avatar_media_jobs "
        "WHERE assistant_id = %s AND state = ANY(%s);",
        (old_assistant_identifier, list(NON_TERMINAL_DURABLE_MEDIA_JOB_STATES)),
    )
    if running_job_count:
        raise AvatarIdentifierConflictError(
            f"Avatar {old_assistant_identifier} has {running_job_count} unfinished "
            "job(s) in avatar_media_jobs. Wait for the jobs to finish first."
        )


async def _rekey_store_rows(
    cursor: Any, old_assistant_identifier: str, new_assistant_identifier: str
) -> dict[str, int]:
    """Move the store rows and embeddings to the new assistant identifier."""
    old = old_assistant_identifier
    new = new_assistant_identifier
    await cursor.execute(
        SQL_COPY_STORE_ROWS_UNDER_NEW_IDENTIFIER,
        (old, new, old, new, old, new, old, old),
    )
    copied_store_row_count = cursor.rowcount
    await cursor.execute(
        SQL_REPOINT_STORE_VECTORS_TO_NEW_IDENTIFIER, (old, new, old, new, old, old)
    )
    repointed_store_vector_count = cursor.rowcount
    await cursor.execute(SQL_DELETE_STORE_ROWS_UNDER_OLD_IDENTIFIER, (old, old))
    deleted_store_row_count = cursor.rowcount
    if deleted_store_row_count != copied_store_row_count:
        # Raising inside the transaction rolls every statement back.
        raise RuntimeError(
            f"Store re-key copied {copied_store_row_count} rows but deleted "
            f"{deleted_store_row_count} rows; refusing to commit."
        )
    await cursor.execute(
        SQL_REWRITE_STORE_VALUES_MENTIONING_OLD_IDENTIFIER, (old, new, old)
    )
    rewritten_store_value_count = cursor.rowcount
    return {
        "store_rows_moved": copied_store_row_count,
        "store_vectors_repointed": repointed_store_vector_count,
        "store_values_rewritten_in_place": rewritten_store_value_count,
    }


async def _rekey_application_tables(
    cursor: Any,
    existing_table_names: set[str],
    old_assistant_identifier: str,
    new_assistant_identifier: str,
) -> dict[str, int]:
    """Update the assistant identifier column of every existing inventory table."""
    updated_row_counts: dict[str, int] = {}
    for table_name, column_name in APPLICATION_TABLE_IDENTIFIER_COLUMNS.items():
        if table_name not in existing_table_names:
            continue
        await cursor.execute(
            f"UPDATE {table_name} SET {column_name} = %s WHERE {column_name} = %s;",
            (new_assistant_identifier, old_assistant_identifier),
        )
        updated_row_counts[table_name] = cursor.rowcount
    return updated_row_counts


async def _delete_new_assistant_after_failure(
    langgraph_sdk_client: Any,
    new_assistant_identifier: str,
    headers: dict | None,
) -> None:
    """Remove the copied assistant so a failed re-key leaves no second avatar."""
    try:
        await langgraph_sdk_client.assistants.delete(
            assistant_id=new_assistant_identifier, headers=headers
        )
    except Exception:  # noqa: BLE001 - the original failure is the one to report
        logger.exception(
            "Re-key failed AND the copied assistant %s could not be deleted; "
            "delete assistant %s by hand.",
            new_assistant_identifier,
            new_assistant_identifier,
        )


async def reassign_avatar_identifier(
    pool: Any,
    langgraph_sdk_client: Any,
    old_assistant_identifier: str,
    new_assistant_identifier: str,
    headers: dict | None = None,
) -> dict:
    """Move one avatar and every row keyed to the avatar under a new identifier.

    Sequence: refusal checks, create the new assistant through the LangGraph
    SDK as a copy of the old assistant, ONE database transaction that re-keys
    the store and every application table, and finally delete the old
    assistant through the LangGraph SDK. A failing transaction is rolled back
    and the copied assistant is deleted again.

    Raises ``InvalidAvatarIdentifierError`` (400), ``AvatarNotFoundError``
    (404) or ``AvatarIdentifierConflictError`` (409) before anything is
    written. Returns the old and new identifiers plus per-table and store row
    counts; ``old_assistant_deleted`` is false when the data moved but the old
    assistant record could not be deleted afterwards.
    """
    old_assistant_identifier = str(old_assistant_identifier).strip()
    new_assistant_identifier = normalize_new_assistant_identifier(
        new_assistant_identifier
    )
    if old_assistant_identifier.lower() == new_assistant_identifier:
        raise InvalidAvatarIdentifierError(
            "The new assistant identifier equals the current assistant identifier."
        )

    try:
        old_assistant = await langgraph_sdk_client.assistants.get(
            old_assistant_identifier, headers=headers
        )
    except Exception as lookup_error:  # noqa: BLE001 - the SDK raises per status
        raise AvatarNotFoundError(
            f"Could not load avatar {old_assistant_identifier}: {lookup_error}"
        ) from lookup_error
    if not old_assistant:
        raise AvatarNotFoundError(f"No avatar {old_assistant_identifier} exists.")

    old_assistant_metadata = dict(old_assistant.get("metadata") or {})
    if old_assistant_metadata.get("is_personal_avatar_of_creator"):
        raise AvatarIdentifierConflictError(
            f"Avatar {old_assistant_identifier} is a personal avatar. The personal "
            "avatar pointer, the connected accounts and the voice corpus assume a "
            "stable identifier, so a personal avatar cannot be re-keyed."
        )

    async with pool.connection() as connection:
        async with connection.cursor() as cursor:
            existing_table_names = await _existing_table_names(cursor)
            await _refuse_when_new_identifier_is_taken(
                cursor, existing_table_names, new_assistant_identifier
            )
            await _refuse_when_avatar_was_conversed_with(
                cursor, existing_table_names, old_assistant_identifier
            )
            await _refuse_when_durable_media_job_is_running(
                cursor, existing_table_names, old_assistant_identifier
            )

    # (a) The copy. ``if_exists="raise"`` makes the LangGraph API itself refuse
    # an identifier that appeared between the check above and this call.
    create_arguments: dict[str, Any] = {
        "graph_id": old_assistant.get("graph_id"),
        "name": old_assistant.get("name"),
        "description": old_assistant.get("description"),
        "metadata": old_assistant_metadata,
        "assistant_id": new_assistant_identifier,
        "if_exists": "raise",
        "headers": headers,
    }
    # The LangGraph API refuses a create call carrying both
    # ``config.configurable`` and ``context``, and mirrors one into the other,
    # so the context is sent only when the config has no configurable section.
    old_assistant_config = old_assistant.get("config") or {}
    old_assistant_context = old_assistant.get("context") or {}
    if old_assistant_config:
        create_arguments["config"] = old_assistant_config
    if old_assistant_context and not old_assistant_config.get("configurable"):
        create_arguments["context"] = old_assistant_context
    try:
        await langgraph_sdk_client.assistants.create(**create_arguments)
    except Exception as creation_error:  # noqa: BLE001
        raise AvatarIdentifierConflictError(
            f"Could not create assistant {new_assistant_identifier}: {creation_error}"
        ) from creation_error

    # (b) One transaction for every database row. (c) Any failure rolls the
    # transaction back and removes the copied assistant.
    try:
        async with pool.connection() as connection:
            async with connection.transaction():
                async with connection.cursor() as cursor:
                    # Checked again inside the transaction: a conversation may
                    # have started while the new assistant was being created.
                    await _refuse_when_avatar_was_conversed_with(
                        cursor, existing_table_names, old_assistant_identifier
                    )
                    store_counts = (
                        await _rekey_store_rows(
                            cursor, old_assistant_identifier, new_assistant_identifier
                        )
                        if "store" in existing_table_names
                        else {}
                    )
                    table_counts = await _rekey_application_tables(
                        cursor,
                        existing_table_names,
                        old_assistant_identifier,
                        new_assistant_identifier,
                    )
    except BaseException:
        await _delete_new_assistant_after_failure(
            langgraph_sdk_client, new_assistant_identifier, headers
        )
        raise

    # (d) The old assistant is deleted last, for the reason ``purge_avatar_data``
    # gives: until every dependent row has moved, the old assistant must stay
    # discoverable so the operation can be retried.
    old_assistant_deleted = True
    old_assistant_deletion_error = None
    try:
        await langgraph_sdk_client.assistants.delete(
            assistant_id=old_assistant_identifier, headers=headers
        )
    except Exception as deletion_error:  # noqa: BLE001
        # The data already lives under the new assistant identifier and the
        # transaction is committed, so raising here would report a failure for
        # a re-key that happened. The caller is told the old record remains.
        old_assistant_deleted = False
        old_assistant_deletion_error = str(deletion_error)
        logger.exception(
            "Avatar %s was re-keyed to %s but the old assistant record could not "
            "be deleted.",
            old_assistant_identifier,
            new_assistant_identifier,
        )

    counts = {
        "old_assistant_identifier": old_assistant_identifier,
        "new_assistant_identifier": new_assistant_identifier,
        "old_assistant_deleted": old_assistant_deleted,
        "old_assistant_deletion_error": old_assistant_deletion_error,
        "store": store_counts,
        "tables": table_counts,
    }
    logger.info(
        "Re-keyed avatar %s to %s: %s",
        old_assistant_identifier,
        new_assistant_identifier,
        counts,
    )
    return counts
