"""Elf travel: the places, the travel clock, the location switch, the opening."""

from __future__ import annotations

import asyncio
import random
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

from src.anubis.utils.conversation_starters import CONVERSATION_STARTERS_METADATA_KEY
from src.anubis.utils.elf_travel.locations import (
    ALL_ELF_TRAVEL_LOCATIONS,
    ELF_TRAVEL_LOCATIONS,
    SANTA_CLAUS_VILLAGE,
    SANTA_CLAUS_VILLAGE_PLACE_KEY,
    WONDER_PLACE_KEYS,
    elf_travel_location_for,
)
from src.anubis.utils.elf_travel.prompts import (
    ELF_LOCATION_SECTION_HEADER,
    ELF_TRAVEL_HINT_STARTERS,
    ELF_TRAVEL_OPENING_MESSAGE,
    ELF_TRAVEL_STARTERS_SOURCE,
    build_elf_location_section,
    elf_at_place_prompt,
)
from src.anubis.utils.elf_travel.schedule import (
    choose_daily_place_key,
    elf_place_key_at,
    elf_travel_settings,
    is_elf_travel_avatar,
    next_transition_after,
)
from src.anubis.utils.elf_travel.service import (
    ELF_TRAVEL_METADATA_KEY,
    STATUS_APPLIED,
    STATUS_DISABLED,
    STATUS_MISSING_IMAGE,
    STATUS_UNCHANGED,
    apply_elf_location,
    claim_elf_travel_opening,
    read_elf_location_section,
    record_elf_travel_turn,
)
from src.anubis.utils.elf_travel.state import (
    place_namespace_filename,
    read_travel_state,
)
from src.anubis.utils.geo import GEO_LOCATION_METADATA_KEY, validate_coordinates
from src.anubis.utils.media_generation.portrait_candidates import (
    store_portrait_candidate,
)
from src.anubis.utils.media_generation.reference_image import read_reference_image
from src.anubis.utils.media_generation.reference_subject import (
    assessment_store_fields,
    default_assessment,
)

ELF_ASSISTANT_ID = "7312b6f8-2d8e-4917-bf69-aed939e1aef8"
CREATOR_ID = "creator-1"
NEW_YORK = ZoneInfo("America/New_York")


def travel_context(**overrides: Any) -> SimpleNamespace:
    values = {
        "elf_travel_enabled": "TRUE",
        "elf_travel_assistant_id": ELF_ASSISTANT_ID,
        "elf_travel_time_zone": "America/New_York",
        "elf_travel_day_start_hour": 7,
        "elf_travel_day_end_hour": 19,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def new_york(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=NEW_YORK)


class FakeStore:
    def __init__(self) -> None:
        self.rows: dict[tuple[tuple[str, ...], str], dict[str, Any]] = {}

    async def aget(self, namespace: tuple[str, ...], key: str) -> Any:
        value = self.rows.get((tuple(namespace), key))
        return None if value is None else SimpleNamespace(value=value)

    async def aput(
        self, namespace: tuple[str, ...], key: str, value: dict[str, Any], index: Any = None
    ) -> None:
        self.rows[(tuple(namespace), key)] = value


class FakePool:
    """Answers the one SELECT and the one UPDATE the Elf travel service sends."""

    def __init__(self, metadata: dict[str, Any] | None) -> None:
        self.metadata = metadata
        self.update_count = 0

    @asynccontextmanager
    async def connection(self):
        yield self

    @asynccontextmanager
    async def cursor(self):
        yield self

    async def execute(self, sql: str, parameters: tuple) -> None:
        self._last_sql = sql
        if sql.lstrip().upper().startswith("UPDATE"):
            patch = parameters[0].obj
            self.metadata = {**(self.metadata or {}), **patch}
            self.update_count += 1

    async def fetchone(self):
        return None if self.metadata is None else (dict(self.metadata),)


async def seed_place_images(store: FakeStore, place_keys: list[str]) -> None:
    for place_key in place_keys:
        await store_portrait_candidate(
            store,
            user_id=CREATOR_ID,
            assistant_id=ELF_ASSISTANT_ID,
            namespace_filename=place_namespace_filename(place_key),
            filename=f"{place_key}.jpg",
            image_data_uri=f"data:image/jpeg;base64,{place_key}",
            reference_document_json={"kwargs": {"page_content": place_key}},
            assessment_fields=assessment_store_fields(default_assessment()),
        )


def run(coroutine):
    return asyncio.run(coroutine)


# --- places -----------------------------------------------------------------


def test_twenty_two_places_with_valid_coordinates_and_three_hints():
    assert len(ELF_TRAVEL_LOCATIONS) == 21
    assert len(ALL_ELF_TRAVEL_LOCATIONS) == 22
    assert len({location.place_key for location in ALL_ELF_TRAVEL_LOCATIONS}) == 22
    for location in ALL_ELF_TRAVEL_LOCATIONS:
        validate_coordinates(location.latitude, location.longitude)
        assert len(location.hints) == 3 and all(location.hints)
        assert location.scene_description
    assert (SANTA_CLAUS_VILLAGE.latitude, SANTA_CLAUS_VILLAGE.longitude) == (
        66.5436,
        25.8472,
    )
    for wonder_list in (
        "seven_wonders_of_the_world",
        "seven_wonders_of_the_natural_world",
        "seven_wonders_of_the_ancient_world",
    ):
        assert (
            sum(location.wonder_list == wonder_list for location in ELF_TRAVEL_LOCATIONS)
            == 7
        )


def test_hints_never_name_the_place():
    for location in ELF_TRAVEL_LOCATIONS:
        for hint in location.hints[:2]:
            assert location.place_name.lower() not in hint.lower()


def test_image_prompt_names_the_scene_and_forbids_text():
    prompt = elf_at_place_prompt(elf_travel_location_for("petra"))
    assert "Petra in Jordan" in prompt
    assert "Do not add any text" in prompt
    assert "snowy evening" in elf_at_place_prompt(SANTA_CLAUS_VILLAGE)


# --- travel clock -----------------------------------------------------------


def test_place_follows_december_daylight_hours():
    settings = elf_travel_settings(travel_context())
    assert elf_place_key_at(new_york(2026, 12, 23, 6, 59), "petra", settings) == (
        SANTA_CLAUS_VILLAGE_PLACE_KEY
    )
    assert elf_place_key_at(new_york(2026, 12, 23, 7, 0), "petra", settings) == "petra"
    assert elf_place_key_at(new_york(2026, 12, 23, 18, 59), "petra", settings) == "petra"
    assert elf_place_key_at(new_york(2026, 12, 23, 19, 0), "petra", settings) == (
        SANTA_CLAUS_VILLAGE_PLACE_KEY
    )


def test_place_is_home_outside_december():
    settings = elf_travel_settings(travel_context())
    for instant in (new_york(2026, 11, 30, 12), new_york(2027, 1, 1, 12), new_york(2027, 7, 4, 12)):
        assert elf_place_key_at(instant, "petra", settings) == SANTA_CLAUS_VILLAGE_PLACE_KEY
    # 04:30 UTC on 1 December is still 30 November in New York.
    assert (
        elf_place_key_at(datetime(2026, 12, 1, 4, 30, tzinfo=UTC), "petra", settings)
        == SANTA_CLAUS_VILLAGE_PLACE_KEY
    )


def test_daily_choice_never_repeats_inside_a_cycle():
    random_source = random.Random(7)
    visited: list[str] = []
    chosen: list[str] = []
    for _ in range(21):
        place_key, visited = choose_daily_place_key(visited, random_source=random_source)
        chosen.append(place_key)
    assert sorted(chosen) == sorted(WONDER_PLACE_KEYS)
    next_place_key, visited = choose_daily_place_key(visited, random_source=random_source)
    assert next_place_key != chosen[-1]
    assert visited == [next_place_key]


def test_next_transition_is_the_next_boundary_in_utc():
    settings = elf_travel_settings(travel_context())
    assert next_transition_after(new_york(2026, 12, 23, 6, 0), settings) == new_york(
        2026, 12, 23, 7
    ).astimezone(UTC)
    assert next_transition_after(new_york(2026, 12, 23, 7, 0), settings) == new_york(
        2026, 12, 23, 19
    ).astimezone(UTC)
    assert next_transition_after(new_york(2026, 12, 23, 20, 0), settings) == new_york(
        2026, 12, 24, 0
    ).astimezone(UTC)
    # Across the daylight-saving change of 8 March 2026 the answer is still 07:00 local.
    assert next_transition_after(new_york(2026, 3, 8, 0, 30), settings) == new_york(
        2026, 3, 8, 7
    ).astimezone(UTC)


def test_settings_fall_back_on_bad_values():
    settings = elf_travel_settings(
        travel_context(
            elf_travel_time_zone="Nowhere/Nothing",
            elf_travel_day_start_hour="20",
            elf_travel_day_end_hour="5",
        )
    )
    assert settings.time_zone.key == "America/New_York"
    assert (settings.day_start_hour, settings.day_end_hour) == (7, 19)
    assert is_elf_travel_avatar(settings, ELF_ASSISTANT_ID)
    assert not is_elf_travel_avatar(settings, "another-avatar")
    assert not is_elf_travel_avatar(
        elf_travel_settings(travel_context(elf_travel_enabled="FALSE")), ELF_ASSISTANT_ID
    )


# --- location switch --------------------------------------------------------


def test_apply_switches_portrait_pin_and_chips_together_and_is_idempotent():
    async def scenario():
        store = FakeStore()
        original_starters = {
            "starters": ["What is Santa like?", "What do elves eat?", "Tell me a joke"],
            "source": "identity",
            "generated_at": "2026-11-01T00:00:00+00:00",
        }
        pool = FakePool(
            {"user_id": CREATOR_ID, CONVERSATION_STARTERS_METADATA_KEY: original_starters}
        )
        await seed_place_images(
            store, [location.place_key for location in ALL_ELF_TRAVEL_LOCATIONS]
        )
        context = travel_context()

        noon = new_york(2026, 12, 23, 12)
        first = await apply_elf_location(
            store, pool, context, now=noon, random_source=random.Random(3)
        )
        assert first["status"] == STATUS_APPLIED
        daily_place_key = first["daily_place_key"]
        assert daily_place_key in WONDER_PLACE_KEYS
        assert first["place_key"] == daily_place_key
        location = elf_travel_location_for(daily_place_key)
        pin = pool.metadata[GEO_LOCATION_METADATA_KEY]
        assert (pin["latitude"], pin["longitude"]) == (location.latitude, location.longitude)
        assert pin["location_name"] == location.place_name
        portrait = await read_reference_image(store, CREATOR_ID, ELF_ASSISTANT_ID)
        assert portrait["reference_image_data"].endswith(daily_place_key)
        chips = pool.metadata[CONVERSATION_STARTERS_METADATA_KEY]
        assert chips["source"] == ELF_TRAVEL_STARTERS_SOURCE
        assert chips["starters"] == list(ELF_TRAVEL_HINT_STARTERS)
        assert pool.metadata[ELF_TRAVEL_METADATA_KEY] == {"guessing_game_active": True}

        updates_after_first = pool.update_count
        second = await apply_elf_location(store, pool, context, now=noon)
        assert second["status"] == STATUS_UNCHANGED
        assert pool.update_count == updates_after_first

        evening = await apply_elf_location(
            store, pool, context, now=new_york(2026, 12, 23, 19, 30)
        )
        assert evening["place_key"] == SANTA_CLAUS_VILLAGE_PLACE_KEY
        assert evening["daily_place_key"] == daily_place_key
        assert pool.metadata[GEO_LOCATION_METADATA_KEY]["latitude"] == 66.5436
        portrait = await read_reference_image(store, CREATOR_ID, ELF_ASSISTANT_ID)
        assert portrait["reference_image_data"].endswith(SANTA_CLAUS_VILLAGE_PLACE_KEY)

        next_day = await apply_elf_location(
            store, pool, context, now=new_york(2026, 12, 24, 9)
        )
        assert next_day["daily_place_key"] != daily_place_key
        assert next_day["place_key"] == next_day["daily_place_key"]

        january = await apply_elf_location(
            store, pool, context, now=new_york(2027, 1, 1, 12)
        )
        assert january["place_key"] == SANTA_CLAUS_VILLAGE_PLACE_KEY
        restored = pool.metadata[CONVERSATION_STARTERS_METADATA_KEY]
        assert restored["starters"] == original_starters["starters"]
        assert restored["source"] == "identity"
        assert restored["generated_at"] != original_starters["generated_at"]
        assert pool.metadata[ELF_TRAVEL_METADATA_KEY] == {"guessing_game_active": False}
        travel_state = await read_travel_state(store, CREATOR_ID, ELF_ASSISTANT_ID)
        assert travel_state["daily_place_key"] is None

    run(scenario())


def test_apply_leaves_the_elf_in_place_when_the_image_is_missing():
    async def scenario():
        store = FakeStore()
        pool = FakePool({"user_id": CREATOR_ID})
        result = await apply_elf_location(
            store, pool, travel_context(), now=new_york(2026, 12, 23, 12)
        )
        assert result["status"] == STATUS_MISSING_IMAGE
        assert result["place_key"] is None
        assert GEO_LOCATION_METADATA_KEY not in pool.metadata
        assert await read_reference_image(store, CREATOR_ID, ELF_ASSISTANT_ID) is None

    run(scenario())


def test_apply_does_nothing_when_disabled():
    async def scenario():
        pool = FakePool({"user_id": CREATOR_ID})
        result = await apply_elf_location(
            FakeStore(), pool, travel_context(elf_travel_enabled="FALSE")
        )
        assert result["status"] == STATUS_DISABLED
        assert pool.update_count == 0

    run(scenario())


# --- opening message --------------------------------------------------------


def test_opening_is_returned_once_per_visitor_per_day():
    async def scenario():
        store = FakeStore()
        context = travel_context()
        morning = new_york(2026, 12, 23, 9)
        arguments = {"visitor_user_id": "visitor-1", "assistant_id": ELF_ASSISTANT_ID}
        assert (
            await claim_elf_travel_opening(store, context, now=morning, **arguments)
            == ELF_TRAVEL_OPENING_MESSAGE
        )
        assert await claim_elf_travel_opening(store, context, now=morning, **arguments) is None
        # Another visitor, and the same visitor on the next day, are greeted.
        assert await claim_elf_travel_opening(
            store, context, now=morning, visitor_user_id="visitor-2", assistant_id=ELF_ASSISTANT_ID
        )
        assert await claim_elf_travel_opening(
            store, context, now=new_york(2026, 12, 24, 9), **arguments
        )

    run(scenario())


def test_opening_is_never_returned_for_another_avatar_or_another_month():
    async def scenario():
        store = FakeStore()
        context = travel_context()
        assert (
            await claim_elf_travel_opening(
                store,
                context,
                now=new_york(2026, 12, 23, 9),
                visitor_user_id="visitor-1",
                assistant_id="another-avatar",
            )
            is None
        )
        assert (
            await claim_elf_travel_opening(
                store,
                context,
                now=new_york(2026, 11, 23, 9),
                visitor_user_id="visitor-1",
                assistant_id=ELF_ASSISTANT_ID,
            )
            is None
        )

    run(scenario())


def test_a_visitor_who_talked_before_being_greeted_is_greeted_once():
    async def scenario():
        store = FakeStore()
        context = travel_context()
        morning = new_york(2026, 12, 23, 9)
        arguments = {"visitor_user_id": "visitor-1", "assistant_id": ELF_ASSISTANT_ID}
        assert (
            await record_elf_travel_turn(
                store, context, now=morning, thread_id="thread-1", thread_is_new=False, **arguments
            )
            is None
        )
        assert (
            await claim_elf_travel_opening(store, context, now=morning, **arguments)
            == ELF_TRAVEL_OPENING_MESSAGE
        )
        # The greeting still reaches the next new thread, so it survives a reload.
        assert (
            await record_elf_travel_turn(
                store, context, now=morning, thread_id="thread-2", thread_is_new=True, **arguments
            )
            == ELF_TRAVEL_OPENING_MESSAGE
        )
        assert await claim_elf_travel_opening(store, context, now=morning, **arguments) is None

    run(scenario())


def test_the_shown_opening_is_written_to_the_first_new_thread_only():
    async def scenario():
        store = FakeStore()
        context = travel_context()
        morning = new_york(2026, 12, 23, 9)
        arguments = {"visitor_user_id": "visitor-1", "assistant_id": ELF_ASSISTANT_ID}
        await claim_elf_travel_opening(store, context, now=morning, **arguments)
        # A turn in an older thread does not receive the opening message.
        assert (
            await record_elf_travel_turn(
                store, context, now=morning, thread_id="old", thread_is_new=False, **arguments
            )
            is None
        )
        assert (
            await record_elf_travel_turn(
                store, context, now=morning, thread_id="new", thread_is_new=True, **arguments
            )
            == ELF_TRAVEL_OPENING_MESSAGE
        )
        assert (
            await record_elf_travel_turn(
                store, context, now=morning, thread_id="newer", thread_is_new=True, **arguments
            )
            is None
        )

    run(scenario())


# --- system prompt section --------------------------------------------------


def test_location_section_carries_hints_and_the_rule():
    location = elf_travel_location_for("machu_picchu")
    section = build_elf_location_section(
        location, guessing_game_active=True, opening_was_asked=True
    )
    assert section.startswith(ELF_LOCATION_SECTION_HEADER)
    for hint in location.hints:
        assert hint in section
    assert 'Do not say the name "Machu Picchu"' in section
    assert ELF_TRAVEL_OPENING_MESSAGE in section
    at_home = build_elf_location_section(SANTA_CLAUS_VILLAGE, guessing_game_active=False)
    assert "Santa Claus Village" in at_home and "Hint 1" not in at_home


def test_location_section_says_which_guesses_are_correct():
    for location in ALL_ELF_TRAVEL_LOCATIONS:
        section = build_elf_location_section(location, guessing_game_active=True)
        assert location.accepted_guesses
        for guess in location.accepted_guesses:
            assert guess in section
        assert "Judge the meaning, not the spelling" in section
        assert "Do not say that the person guessed the place" in section
    # The guess the Elf avatar wrongly rejected on 2026-12-23.
    assert "Santa's Workshop" in SANTA_CLAUS_VILLAGE.accepted_guesses


def test_location_section_is_empty_for_every_other_avatar():
    async def scenario():
        store = FakeStore()
        context = travel_context()
        assert (
            await read_elf_location_section(
                store, context, creator_id=CREATOR_ID, assistant_id="another-avatar"
            )
            == ""
        )
        pool = FakePool({"user_id": CREATOR_ID})
        await seed_place_images(
            store, [location.place_key for location in ALL_ELF_TRAVEL_LOCATIONS]
        )
        noon = new_york(2026, 12, 23, 12)
        applied = await apply_elf_location(store, pool, context, now=noon)
        section = await read_elf_location_section(
            store,
            context,
            creator_id=CREATOR_ID,
            assistant_id=ELF_ASSISTANT_ID,
            visitor_user_id="visitor-1",
            now=noon,
        )
        assert elf_travel_location_for(applied["place_key"]).place_name in section

    run(scenario())
