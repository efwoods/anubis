"""Unit tests for re-keying an avatar to a chosen assistant identifier.

``POST /create_avatar`` always generates a random assistant identifier, and
``reassign_avatar_identifier`` moves a freshly created avatar under a specific
UUID. What is pinned down:

- **A namespace segment is replaced, never a substring.** ``store.prefix`` is
  the namespace joined with dots, and a longer segment that merely contains
  the old assistant identifier belongs to something else.
- **Every refusal happens before anything is written**: an invalid UUID, a
  taken identifier, a personal avatar, an avatar that was conversed with.
- **A failing transaction leaves no second avatar**: the copied assistant is
  deleted again and the old assistant is kept.
- **The call order**: the new assistant is created before the transaction and
  the old assistant is deleted last.

No database is involved: the pool, the connection and the cursor are fakes that
record every statement, and the LangGraph SDK client is a fake as well.
"""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from src.anubis.utils import avatar_identifier_reassignment as reassignment_module
from src.anubis.utils.avatar_identifier_reassignment import (
    APPLICATION_TABLE_IDENTIFIER_COLUMNS,
    AvatarIdentifierConflictError,
    AvatarNotFoundError,
    InvalidAvatarIdentifierError,
    reassign_avatar_identifier,
    replace_namespace_prefix_segment,
)

OLD_ASSISTANT_IDENTIFIER = "11111111-1111-4111-8111-111111111111"
NEW_ASSISTANT_IDENTIFIER = "bdb8e135-0016-491f-b273-f945824dcefc"
CREATOR_IDENTIFIER = "creator-user"

ALL_TABLE_NAMES = {
    *APPLICATION_TABLE_IDENTIFIER_COLUMNS,
    "run",
    "cron",
    "thread",
    "store",
    "store_vectors",
    "assistant",
}


class _FakeCursor:
    """Records statements and answers counts from the owning fake database."""

    def __init__(self, database):
        self.database = database
        self.rowcount = 0
        self._rows = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exception_details):
        return False

    async def execute(self, statement, parameters=()):
        normalized_statement = " ".join(statement.split())
        self.database.events.append(("sql", normalized_statement, tuple(parameters)))
        if self.database.failing_fragment and (
            self.database.failing_fragment in normalized_statement
        ):
            raise RuntimeError("the database refused the statement")
        if "information_schema.tables" in normalized_statement:
            self._rows = [(name,) for name in self.database.existing_table_names]
            return
        if normalized_statement.startswith("SELECT count(*)"):
            self._rows = [
                (self.database.count_for(normalized_statement, tuple(parameters)),)
            ]
            return
        self._rows = []
        self.rowcount = self.database.rowcount_for(normalized_statement)

    async def fetchone(self):
        return self._rows[0] if self._rows else None

    async def fetchall(self):
        return list(self._rows)


class _FakeTransaction:
    def __init__(self, database):
        self.database = database

    async def __aenter__(self):
        self.database.events.append(("transaction", "begin"))
        return self

    async def __aexit__(self, exception_type, exception, traceback):
        self.database.events.append(
            ("transaction", "rollback" if exception_type else "commit")
        )
        return False


class _FakeConnection:
    def __init__(self, database):
        self.database = database

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exception_details):
        return False

    def cursor(self):
        return _FakeCursor(self.database)

    def transaction(self):
        return _FakeTransaction(self.database)


class _FakeDatabase:
    """Stands in for the psycopg pool. ``counts`` maps a statement fragment and
    an identifier to the count the fake database answers with."""

    def __init__(self, events, existing_table_names=None):
        self.events = events
        self.existing_table_names = set(
            ALL_TABLE_NAMES if existing_table_names is None else existing_table_names
        )
        self.counts: dict[tuple[str, str], int] = {}
        self.failing_fragment: str | None = None

    def connection(self):
        return _FakeConnection(self)

    def count_for(self, statement, parameters):
        for (fragment, identifier), count in self.counts.items():
            if fragment in statement and identifier in parameters:
                return count
        return 0

    def rowcount_for(self, statement):
        if statement.startswith("INSERT INTO store"):
            return 7
        if statement.startswith("UPDATE store_vectors"):
            return 5
        if statement.startswith("DELETE FROM store"):
            return 7
        if statement.startswith("UPDATE store SET value"):
            return 2
        return 1


class _FakeAssistants:
    def __init__(self, events, old_assistant):
        self.events = events
        self.old_assistant = old_assistant
        self.creation_error = None
        self.deletion_error_for = None

    async def get(self, assistant_id, headers=None):
        if self.old_assistant is None:
            raise RuntimeError("404 Not Found")
        return self.old_assistant

    async def create(self, **arguments):
        self.events.append(("create", arguments))
        if self.creation_error is not None:
            raise self.creation_error
        return {"assistant_id": arguments["assistant_id"]}

    async def delete(self, assistant_id, **arguments):
        self.events.append(("delete", assistant_id))
        if assistant_id == self.deletion_error_for:
            raise RuntimeError("the LangGraph API refused the deletion")


def _old_assistant(**metadata_overrides):
    return {
        "assistant_id": OLD_ASSISTANT_IDENTIFIER,
        "graph_id": "Anubis",
        "name": "Aristotle",
        "description": "A philosopher.",
        "config": {},
        "context": {},
        "metadata": {
            "user_id": CREATOR_IDENTIFIER,
            "is_public": True,
            "is_personal_avatar_of_creator": False,
            **metadata_overrides,
        },
    }


@pytest.fixture
def environment():
    events: list = []
    database = _FakeDatabase(events)
    assistants = _FakeAssistants(events, _old_assistant())
    return SimpleNamespace(
        events=events,
        database=database,
        assistants=assistants,
        client=SimpleNamespace(assistants=assistants),
    )


async def _reassign(environment, new_assistant_identifier=NEW_ASSISTANT_IDENTIFIER):
    return await reassign_avatar_identifier(
        environment.database,
        environment.client,
        OLD_ASSISTANT_IDENTIFIER,
        new_assistant_identifier,
        headers={"API-KEY": "sk-test-key"},
    )


def _nothing_was_written(events) -> bool:
    return not any(
        event[0] in ("create", "delete", "transaction")
        or (
            event[0] == "sql"
            and event[1].split()[0] in ("INSERT", "UPDATE", "DELETE")
        )
        for event in events
    )


# --- the namespace segment rule -------------------------------------------


def test_a_whole_namespace_segment_is_replaced_in_every_position():
    for namespace_prefix, expected_prefix in [
        ("user.OLD.identity", "user.NEW.identity"),
        ("OLD.creator_id", "NEW.creator_id"),
        ("OLD.user.identity", "NEW.user.identity"),
        ("user.OLD.analysis.OLD", "user.NEW.analysis.NEW"),
        ("OLD", "NEW"),
    ]:
        assert (
            replace_namespace_prefix_segment(namespace_prefix, "OLD", "NEW")
            == expected_prefix
        )


def test_a_segment_that_only_contains_the_old_identifier_is_left_alone():
    assert (
        replace_namespace_prefix_segment("user.OLDER.xOLD.identity", "OLD", "NEW")
        == "user.OLDER.xOLD.identity"
    )
    assert (
        replace_namespace_prefix_segment("baseline_provenance", "OLD", "NEW")
        == "baseline_provenance"
    )


def test_a_segment_with_stray_whitespace_still_matches():
    # Some creator_id rows were written with a trailing space in the segment.
    assert (
        replace_namespace_prefix_segment("OLD .creator_id", "OLD", "NEW")
        == "NEW.creator_id"
    )


def test_the_store_statements_match_per_segment_and_never_by_pattern():
    for statement in (
        reassignment_module.SQL_COPY_STORE_ROWS_UNDER_NEW_IDENTIFIER,
        reassignment_module.SQL_REPOINT_STORE_VECTORS_TO_NEW_IDENTIFIER,
        reassignment_module.SQL_DELETE_STORE_ROWS_UNDER_OLD_IDENTIFIER,
    ):
        assert "string_to_array(prefix, '.')" in statement
        assert "LIKE" not in statement.upper()


# --- refusals ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_new_identifier_that_is_not_a_uuid_is_refused(environment):
    with pytest.raises(InvalidAvatarIdentifierError) as refusal:
        await _reassign(environment, "aristotle")
    assert refusal.value.status_code == 400
    assert environment.events == []


@pytest.mark.asyncio
async def test_a_new_identifier_equal_to_the_old_identifier_is_refused(environment):
    with pytest.raises(InvalidAvatarIdentifierError):
        await _reassign(environment, OLD_ASSISTANT_IDENTIFIER.upper())
    assert environment.events == []


@pytest.mark.asyncio
async def test_an_avatar_that_does_not_exist_is_refused(environment):
    environment.assistants.old_assistant = None
    with pytest.raises(AvatarNotFoundError) as refusal:
        await _reassign(environment)
    assert refusal.value.status_code == 404
    assert _nothing_was_written(environment.events)


@pytest.mark.asyncio
async def test_a_personal_avatar_is_refused(environment):
    environment.assistants.old_assistant = _old_assistant(
        is_personal_avatar_of_creator=True
    )
    with pytest.raises(AvatarIdentifierConflictError) as refusal:
        await _reassign(environment)
    assert refusal.value.status_code == 409
    assert "personal avatar" in str(refusal.value)
    assert _nothing_was_written(environment.events)


@pytest.mark.parametrize(
    "statement_fragment",
    [
        "FROM assistant WHERE",
        "FROM store WHERE",
        "FROM api_metrics WHERE",
        "FROM connected_accounts WHERE personal_avatar_id",
        "FROM run WHERE",
    ],
)
@pytest.mark.asyncio
async def test_a_new_identifier_that_already_appears_is_refused(
    environment, statement_fragment
):
    environment.database.counts[(statement_fragment, NEW_ASSISTANT_IDENTIFIER)] = 1
    with pytest.raises(AvatarIdentifierConflictError) as refusal:
        await _reassign(environment)
    assert NEW_ASSISTANT_IDENTIFIER in str(refusal.value)
    assert _nothing_was_written(environment.events)


@pytest.mark.parametrize(
    "statement_fragment", ["FROM thread WHERE", "FROM run WHERE", "FROM cron WHERE"]
)
@pytest.mark.asyncio
async def test_an_avatar_that_was_conversed_with_is_refused(
    environment, statement_fragment
):
    environment.database.counts[(statement_fragment, OLD_ASSISTANT_IDENTIFIER)] = 3
    with pytest.raises(AvatarIdentifierConflictError) as refusal:
        await _reassign(environment)
    assert refusal.value.status_code == 409
    assert _nothing_was_written(environment.events)


@pytest.mark.asyncio
async def test_an_unfinished_durable_media_job_is_refused(environment):
    environment.database.counts[
        ("FROM avatar_media_jobs WHERE assistant_id = %s AND state", OLD_ASSISTANT_IDENTIFIER)
    ] = 1
    with pytest.raises(AvatarIdentifierConflictError) as refusal:
        await _reassign(environment)
    assert "avatar_media_jobs" in str(refusal.value)
    assert _nothing_was_written(environment.events)


@pytest.mark.asyncio
async def test_a_refused_creation_of_the_new_assistant_is_a_conflict(environment):
    environment.assistants.creation_error = RuntimeError("409 Conflict")
    with pytest.raises(AvatarIdentifierConflictError):
        await _reassign(environment)
    assert not any(event[0] in ("transaction", "delete") for event in environment.events)


# --- rollback ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_failing_transaction_rolls_back_and_deletes_the_new_assistant(
    environment,
):
    environment.database.failing_fragment = "UPDATE store_vectors"
    with pytest.raises(RuntimeError, match="refused the statement"):
        await _reassign(environment)

    assert ("transaction", "rollback") in environment.events
    assert ("transaction", "commit") not in environment.events
    deleted_identifiers = [
        event[1] for event in environment.events if event[0] == "delete"
    ]
    # Only the copy is removed; the old assistant is still the avatar.
    assert deleted_identifiers == [NEW_ASSISTANT_IDENTIFIER]
    assert environment.events.index(
        ("transaction", "rollback")
    ) < environment.events.index(("delete", NEW_ASSISTANT_IDENTIFIER))


@pytest.mark.asyncio
async def test_a_conversation_started_during_the_rekey_rolls_back(environment):
    thread_checks = {"count": 0}
    original_count_for = environment.database.count_for

    def _count_for(statement, parameters):
        if "FROM thread WHERE" in statement:
            thread_checks["count"] += 1
            # The first check (before the copy) sees no thread; the second
            # check, inside the transaction, sees a thread.
            return 0 if thread_checks["count"] == 1 else 1
        return original_count_for(statement, parameters)

    environment.database.count_for = _count_for
    with pytest.raises(AvatarIdentifierConflictError):
        await _reassign(environment)
    assert ("transaction", "rollback") in environment.events
    assert [event[1] for event in environment.events if event[0] == "delete"] == [
        NEW_ASSISTANT_IDENTIFIER
    ]


# --- the happy path -----------------------------------------------------------


@pytest.mark.asyncio
async def test_the_new_assistant_is_created_first_and_the_old_assistant_deleted_last(
    environment,
):
    counts = await _reassign(environment)

    event_kinds = [
        event[0] if event[0] != "transaction" else f"transaction:{event[1]}"
        for event in environment.events
    ]
    create_position = event_kinds.index("create")
    begin_position = event_kinds.index("transaction:begin")
    commit_position = event_kinds.index("transaction:commit")
    delete_position = event_kinds.index("delete")
    assert create_position < begin_position < commit_position < delete_position
    assert delete_position == len(environment.events) - 1
    assert environment.events[delete_position] == ("delete", OLD_ASSISTANT_IDENTIFIER)

    # The copy carries the old record under the new identifier.
    created_with = environment.events[create_position][1]
    assert created_with["assistant_id"] == NEW_ASSISTANT_IDENTIFIER
    assert created_with["graph_id"] == "Anubis"
    assert created_with["name"] == "Aristotle"
    assert created_with["description"] == "A philosopher."
    assert created_with["metadata"]["user_id"] == CREATOR_IDENTIFIER
    assert created_with["if_exists"] == "raise"

    # Inside the transaction: copy the store rows, repoint the embeddings,
    # delete the old store rows, rewrite the remaining values, then the tables.
    writes = [
        event[1]
        for event in environment.events[begin_position:commit_position]
        if event[0] == "sql" and event[1].split()[0] in ("INSERT", "UPDATE", "DELETE")
    ]
    assert writes[0].startswith("INSERT INTO store")
    assert writes[1].startswith("UPDATE store_vectors")
    assert writes[2].startswith("DELETE FROM store")
    assert writes[3].startswith("UPDATE store SET value")
    updated_table_names = [statement.split()[1] for statement in writes[4:]]
    assert updated_table_names == list(APPLICATION_TABLE_IDENTIFIER_COLUMNS)
    assert (
        "UPDATE connected_accounts SET personal_avatar_id = %s "
        "WHERE personal_avatar_id = %s;" in writes
    )
    # No statement ever rewrites the primary key of the assistant table.
    assert not any(statement.startswith("UPDATE assistant ") for statement in writes)

    assert counts["old_assistant_identifier"] == OLD_ASSISTANT_IDENTIFIER
    assert counts["new_assistant_identifier"] == NEW_ASSISTANT_IDENTIFIER
    assert counts["old_assistant_deleted"] is True
    assert counts["store"] == {
        "store_rows_moved": 7,
        "store_vectors_repointed": 5,
        "store_values_rewritten_in_place": 2,
    }
    assert counts["tables"] == dict.fromkeys(APPLICATION_TABLE_IDENTIFIER_COLUMNS, 1)


@pytest.mark.asyncio
async def test_a_table_that_does_not_exist_is_skipped(environment):
    environment.database.existing_table_names = {
        "assistant",
        "store",
        "store_vectors",
        "thread",
        "api_metrics",
    }
    counts = await _reassign(environment)
    assert counts["tables"] == {"api_metrics": 1}
    assert not any(
        event[0] == "sql" and "phone_calls" in event[1] for event in environment.events
    )


@pytest.mark.asyncio
async def test_the_new_identifier_is_normalized_to_canonical_form(environment):
    counts = await _reassign(environment, f"  {NEW_ASSISTANT_IDENTIFIER.upper()} ")
    assert counts["new_assistant_identifier"] == NEW_ASSISTANT_IDENTIFIER


@pytest.mark.asyncio
async def test_a_failed_deletion_of_the_old_assistant_is_reported_not_raised(
    environment,
):
    environment.assistants.deletion_error_for = OLD_ASSISTANT_IDENTIFIER
    counts = await _reassign(environment)
    assert ("transaction", "commit") in environment.events
    assert counts["old_assistant_deleted"] is False
    assert "refused the deletion" in counts["old_assistant_deletion_error"]


# --- the route -----------------------------------------------------------------


def _administrator():
    return {"API_KEY": "sk-test-key", "identities": [{"user_id": "the-admin"}]}


def _request(research_jobs=None, media_jobs=None):
    state = SimpleNamespace(
        context=SimpleNamespace(admin_user_id="the-admin"),
        pool=object(),
        research_jobs=research_jobs or {},
        media_jobs=media_jobs or {},
    )
    return SimpleNamespace(app=SimpleNamespace(state=state))


@pytest.fixture
def route_environment(monkeypatch):
    from src.api import webapp as webapp_module

    calls = {"reassign": [], "invalidated": []}

    async def _reassign_stub(**arguments):
        calls["reassign"].append(arguments)
        return {
            "old_assistant_identifier": arguments["old_assistant_identifier"],
            "new_assistant_identifier": NEW_ASSISTANT_IDENTIFIER,
            "old_assistant_deleted": True,
            "store": {},
            "tables": {},
        }

    monkeypatch.setattr(
        reassignment_module, "reassign_avatar_identifier", _reassign_stub
    )
    monkeypatch.setattr(webapp_module, "get_client", lambda headers=None: object())
    monkeypatch.setattr(
        webapp_module,
        "invalidate_store_cache_for_assistant",
        lambda assistant_id: calls["invalidated"].append(assistant_id),
    )
    return SimpleNamespace(webapp=webapp_module, calls=calls, monkeypatch=monkeypatch)


@pytest.mark.asyncio
async def test_the_route_refuses_everyone_but_the_administrator(route_environment):
    with pytest.raises(HTTPException) as refusal:
        await route_environment.webapp.reassign_avatar_identifier_route(
            _request(),
            OLD_ASSISTANT_IDENTIFIER,
            NEW_ASSISTANT_IDENTIFIER,
            current_user={"API_KEY": "k", "identities": [{"user_id": "someone-else"}]},
        )
    assert refusal.value.status_code == 403
    assert route_environment.calls["reassign"] == []


@pytest.mark.parametrize("registry_name", ["research_jobs", "media_jobs"])
@pytest.mark.asyncio
async def test_the_route_refuses_while_a_job_is_unfinished(
    route_environment, registry_name
):
    running_job = SimpleNamespace(
        job_id="job-1", assistant_id=OLD_ASSISTANT_IDENTIFIER, finished_at=None
    )
    with pytest.raises(HTTPException) as refusal:
        await route_environment.webapp.reassign_avatar_identifier_route(
            _request(**{registry_name: {"job-1": running_job}}),
            OLD_ASSISTANT_IDENTIFIER,
            NEW_ASSISTANT_IDENTIFIER,
            current_user=_administrator(),
        )
    assert refusal.value.status_code == 409
    assert refusal.value.detail["unfinished_jobs"][registry_name] == ["job-1"]
    assert route_environment.calls["reassign"] == []


@pytest.mark.asyncio
async def test_the_route_ignores_finished_jobs_and_jobs_of_other_avatars(
    route_environment,
):
    finished_job = SimpleNamespace(
        job_id="job-1", assistant_id=OLD_ASSISTANT_IDENTIFIER, finished_at=12.0
    )
    other_avatar_job = SimpleNamespace(
        job_id="job-2", assistant_id="another-avatar", finished_at=None
    )
    body = await route_environment.webapp.reassign_avatar_identifier_route(
        _request(
            research_jobs={"job-1": finished_job},
            media_jobs={"job-2": other_avatar_job},
        ),
        OLD_ASSISTANT_IDENTIFIER,
        NEW_ASSISTANT_IDENTIFIER,
        current_user=_administrator(),
    )
    assert body["reassigned"] is True
    assert body["old_assistant_identifier"] == OLD_ASSISTANT_IDENTIFIER
    assert body["new_assistant_identifier"] == NEW_ASSISTANT_IDENTIFIER
    # Both identifiers are dropped from the process-local store cache.
    assert route_environment.calls["invalidated"] == [
        OLD_ASSISTANT_IDENTIFIER,
        NEW_ASSISTANT_IDENTIFIER,
    ]
    assert route_environment.calls["reassign"][0]["headers"] == {
        "API-KEY": "sk-test-key"
    }


@pytest.mark.parametrize(
    ("refusal_class", "expected_status_code"),
    [
        (InvalidAvatarIdentifierError, 400),
        (AvatarNotFoundError, 404),
        (AvatarIdentifierConflictError, 409),
    ],
)
@pytest.mark.asyncio
async def test_the_route_maps_each_refusal_to_the_status_code_of_the_refusal(
    route_environment, refusal_class, expected_status_code
):
    async def _refuse(**arguments):
        raise refusal_class("refused for a stated reason")

    route_environment.monkeypatch.setattr(
        reassignment_module, "reassign_avatar_identifier", _refuse
    )
    with pytest.raises(HTTPException) as refusal:
        await route_environment.webapp.reassign_avatar_identifier_route(
            _request(),
            OLD_ASSISTANT_IDENTIFIER,
            NEW_ASSISTANT_IDENTIFIER,
            current_user=_administrator(),
        )
    assert refusal.value.status_code == expected_status_code
    assert refusal.value.detail == "refused for a stated reason"
    assert route_environment.calls["invalidated"] == []
