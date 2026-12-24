"""Move the Elf avatar: the portrait, the map pin, the hint chips, the opening.

``apply_elf_location`` is idempotent and makes no model call. The function
reads the travel state, chooses the wonder of a new December day, and brings
three things in line with the place the travel clock names: the active
reference image (switched to the portrait candidate of the place, with the
portrait analysis the bootstrap script already paid for), ``metadata.geo_location``
of the assistant row, and ``metadata.conversation_starters`` (hint chips in
December, the ordinary conversation starters during every other month).

The lifespan task holds no caller API key, so the assistant metadata is merged
with SQL on the pool and never through the LangGraph SDK client.

Only the avatar named by ``ELF_TRAVEL_ASSISTANT_ID`` is ever touched.
"""

from __future__ import annotations

import asyncio
import logging
import random
from datetime import UTC, datetime
from typing import Any

from src.anubis.utils.elf_travel.locations import (
    SANTA_CLAUS_VILLAGE,
    SANTA_CLAUS_VILLAGE_PLACE_KEY,
    ElfTravelLocation,
    elf_travel_location_for,
)
from src.anubis.utils.elf_travel.prompts import (
    ELF_TRAVEL_HINT_STARTERS,
    ELF_TRAVEL_OPENING_MESSAGE,
    ELF_TRAVEL_STARTERS_SOURCE,
    build_elf_location_section,
)
from src.anubis.utils.elf_travel.schedule import (
    ElfTravelSettings,
    choose_daily_place_key,
    elf_place_key_at,
    elf_travel_settings,
    is_elf_travel_avatar,
    is_travel_month,
    next_transition_after,
    travel_clock_date,
)
from src.anubis.utils.elf_travel.state import (
    ELF_TRAVEL_STATE_KEY,
    elf_travel_state_namespace,
    place_namespace_filename,
    read_opening_record,
    read_travel_state,
    store_item_value,
    write_opening_record,
    write_travel_state,
)

logger = logging.getLogger(__name__)

ELF_TRAVEL_METADATA_KEY = "elf_travel"
"""Assistant metadata key that tells the browser the avatar plays the guessing game."""

STATUS_DISABLED = "disabled"
STATUS_AVATAR_NOT_FOUND = "avatar_not_found"
STATUS_MISSING_IMAGE = "missing_image"
STATUS_UNCHANGED = "unchanged"
STATUS_APPLIED = "applied"

# Seconds between attempts while the place image of the target is missing
# (the bootstrap script has not been run yet, or one generation failed).
MISSING_IMAGE_RETRY_SECONDS = 900.0


async def read_elf_avatar_record(pool: Any, assistant_id: str) -> dict[str, Any] | None:
    """Return ``{"creator_id", "metadata"}`` of the avatar from the ``assistant`` table."""
    if pool is None or not assistant_id:
        return None
    async with pool.connection() as connection:
        async with connection.cursor() as cursor:
            await cursor.execute(
                "SELECT metadata FROM assistant WHERE assistant_id::text = %s",
                (assistant_id,),
            )
            row = await cursor.fetchone()
    if not row:
        return None
    metadata = row[0] if not isinstance(row, dict) else row.get("metadata")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    creator_id = str(metadata.get("user_id") or "").strip()
    if not creator_id:
        return None
    return {"creator_id": creator_id, "metadata": metadata}


async def merge_elf_avatar_metadata(
    pool: Any, assistant_id: str, metadata_patch: dict[str, Any]
) -> None:
    """Merge ``metadata_patch`` into the metadata of the avatar, key by key."""
    from psycopg.types.json import Jsonb

    async with pool.connection() as connection:
        async with connection.cursor() as cursor:
            await cursor.execute(
                "UPDATE assistant SET metadata = COALESCE(metadata, '{}'::jsonb) || %s, "
                "updated_at = now() WHERE assistant_id::text = %s",
                (Jsonb(metadata_patch), assistant_id),
            )


async def switch_portrait_to_place(
    store: Any, *, creator_id: str, assistant_id: str, location: ElfTravelLocation
) -> bool:
    """Make the place image the active reference image. No model call.

    Returns ``False`` when the place image, or the portrait analysis of the
    place image, has not been stored by the bootstrap script.
    """
    from src.anubis.utils.media_assets import get_media_asset_repository
    from src.anubis.utils.media_generation.portrait_candidates import (
        candidate_reference_analysis,
        read_portrait_candidate,
        switch_portrait_media,
    )
    from src.anubis.utils.media_generation.reference_image import (
        read_reference_image,
        reference_image_lock,
        store_reference_image,
    )

    candidate = await read_portrait_candidate(
        store,
        user_id=creator_id,
        assistant_id=assistant_id,
        namespace_filename=place_namespace_filename(location.place_key),
    )
    analysis = candidate_reference_analysis(candidate)
    if candidate is None or analysis is None:
        return False
    reference_document_json, assessment_fields = analysis
    place_image_data_uri = str(candidate["image_data"])
    async with reference_image_lock(creator_id, assistant_id):
        previous_reference = await read_reference_image(store, creator_id, assistant_id)
        previous_image_data_uri = str(
            (previous_reference or {}).get("reference_image_data") or ""
        )
        if previous_image_data_uri == place_image_data_uri:
            return True
        await store_reference_image(
            store,
            user_id=creator_id,
            assistant_id=assistant_id,
            image_data_uri=place_image_data_uri,
            document_json=reference_document_json,
            assessment_fields=assessment_fields,
            replace=True,
            lock_already_held=True,
        )
    await switch_portrait_media(
        get_media_asset_repository(),
        assistant_id=assistant_id,
        previous_image_data_uri=previous_image_data_uri or None,
        next_image_data_uri=place_image_data_uri,
    )
    return True


def _starters_patch(
    avatar_metadata: dict[str, Any], travel_state: dict[str, Any], *, travel_month: bool
) -> dict[str, Any] | None:
    """Return the ``conversation_starters`` metadata patch, or ``None`` for no change.

    December: the hint chips replace the conversation starters, and the
    replaced conversation starters are kept in ``travel_state``. Every other
    month: the kept conversation starters are put back.
    """
    from src.anubis.utils.conversation_starters import (
        CONVERSATION_STARTERS_METADATA_KEY,
        build_conversation_starters_record,
    )

    current_record = avatar_metadata.get(CONVERSATION_STARTERS_METADATA_KEY)
    current_source = (
        current_record.get("source") if isinstance(current_record, dict) else None
    )
    if travel_month:
        if current_source == ELF_TRAVEL_STARTERS_SOURCE:
            return None
        travel_state["original_conversation_starters"] = current_record
        return {
            CONVERSATION_STARTERS_METADATA_KEY: build_conversation_starters_record(
                list(ELF_TRAVEL_HINT_STARTERS), source=ELF_TRAVEL_STARTERS_SOURCE
            )
        }
    if current_source != ELF_TRAVEL_STARTERS_SOURCE:
        return None
    original_record = travel_state.pop("original_conversation_starters", None)
    if isinstance(original_record, dict):
        # A new stamp makes every browser replace the cached hint chips.
        original_record = {
            **original_record,
            "generated_at": datetime.now(UTC).isoformat(),
        }
    return {CONVERSATION_STARTERS_METADATA_KEY: original_record}


async def apply_elf_location(
    store: Any,
    pool: Any,
    context: Any,
    *,
    now: datetime | None = None,
    random_source: random.Random | None = None,
) -> dict[str, Any]:
    """Bring the portrait, the map pin and the chips of the Elf avatar up to date.

    Returns ``{"status", "place_key", ...}``. Calling the function twice at one
    instant changes nothing the second time.
    """
    from src.anubis.utils.geo import GEO_LOCATION_METADATA_KEY, build_geo_location

    settings = elf_travel_settings(context)
    if not settings.enabled or not settings.assistant_id:
        return {"status": STATUS_DISABLED, "place_key": None}
    assistant_id = settings.assistant_id
    avatar_record = await read_elf_avatar_record(pool, assistant_id)
    if avatar_record is None:
        logger.error("Elf travel: no avatar with assistant_id %s", assistant_id)
        return {"status": STATUS_AVATAR_NOT_FOUND, "place_key": None}
    creator_id = avatar_record["creator_id"]
    avatar_metadata = avatar_record["metadata"]
    instant = now or datetime.now(UTC)
    travel_month = is_travel_month(instant, settings)
    local_date = travel_clock_date(instant, settings)
    travel_state = await read_travel_state(store, creator_id, assistant_id)
    state_changed = False

    if travel_month:
        if travel_state.get("cycle_year") != local_date.year:
            travel_state["cycle_year"] = local_date.year
            travel_state["visited_place_keys"] = []
            state_changed = True
        if travel_state.get("local_date") != local_date.isoformat() or not (
            elf_travel_location_for(travel_state.get("daily_place_key"))
        ):
            daily_place_key, visited_place_keys = choose_daily_place_key(
                travel_state.get("visited_place_keys") or [],
                random_source=random_source,
            )
            travel_state["local_date"] = local_date.isoformat()
            travel_state["daily_place_key"] = daily_place_key
            travel_state["visited_place_keys"] = visited_place_keys
            state_changed = True
            logger.info(
                "Elf travel: the wonder of %s is %s", local_date.isoformat(), daily_place_key
            )
    elif travel_state.get("daily_place_key"):
        travel_state["daily_place_key"] = None
        state_changed = True

    target_place_key = elf_place_key_at(
        instant, travel_state.get("daily_place_key"), settings
    )
    target_location = elf_travel_location_for(target_place_key) or SANTA_CLAUS_VILLAGE
    metadata_patch: dict[str, Any] = {}
    status = STATUS_UNCHANGED
    existing_pin = avatar_metadata.get(GEO_LOCATION_METADATA_KEY)
    existing_pin = existing_pin if isinstance(existing_pin, dict) else {}

    if travel_state.get("applied_place_key") != target_location.place_key:
        portrait_switched = await switch_portrait_to_place(
            store,
            creator_id=creator_id,
            assistant_id=assistant_id,
            location=target_location,
        )
        if portrait_switched:
            metadata_patch[GEO_LOCATION_METADATA_KEY] = build_geo_location(
                target_location.latitude,
                target_location.longitude,
                location_name=target_location.place_name,
                geofence_radius_meters=existing_pin.get("geofence_radius_meters"),
            )
            travel_state["applied_place_key"] = target_location.place_key
            state_changed = True
            status = STATUS_APPLIED
        else:
            status = STATUS_MISSING_IMAGE
            logger.error(
                "Elf travel: no stored image for %s; run "
                "scripts/bootstrap_elf_travel_locations.py. The Elf avatar stays at %s.",
                target_location.place_key,
                travel_state.get("applied_place_key") or "the previous place",
            )

    starters_patch = _starters_patch(
        avatar_metadata, travel_state, travel_month=travel_month
    )
    if starters_patch is not None:
        metadata_patch.update(starters_patch)
        state_changed = True

    travel_flag = {"guessing_game_active": travel_month}
    if avatar_metadata.get(ELF_TRAVEL_METADATA_KEY) != travel_flag:
        metadata_patch[ELF_TRAVEL_METADATA_KEY] = travel_flag

    if metadata_patch:
        await merge_elf_avatar_metadata(pool, assistant_id, metadata_patch)
        if status == STATUS_UNCHANGED:
            status = STATUS_APPLIED
    if state_changed:
        await write_travel_state(store, creator_id, assistant_id, travel_state)
    if status == STATUS_APPLIED:
        logger.info(
            "Elf travel: the Elf avatar is at %s", travel_state.get("applied_place_key")
        )
    return {
        "status": status,
        "place_key": travel_state.get("applied_place_key"),
        "target_place_key": target_location.place_key,
        "daily_place_key": travel_state.get("daily_place_key"),
    }


async def run_elf_travel_scheduler(app: Any) -> None:
    """Lifespan task: apply on boot, then at every transition of the travel clock.

    A timer over known transition times, not a poll. While the place image of
    the target is missing the task tries again every
    ``MISSING_IMAGE_RETRY_SECONDS``, so the Elf avatar moves soon after the
    bootstrap script finishes.
    """
    context = app.state.context
    settings = elf_travel_settings(context)
    logger.info("Elf travel scheduler started for avatar %s", settings.assistant_id)
    while True:
        try:
            result = await apply_elf_location(app.state.store, app.state.pool, context)
            now = datetime.now(UTC)
            sleep_seconds = (
                next_transition_after(now, settings) - now
            ).total_seconds() + 1.0
            if result.get("status") in (STATUS_MISSING_IMAGE, STATUS_AVATAR_NOT_FOUND):
                sleep_seconds = min(sleep_seconds, MISSING_IMAGE_RETRY_SECONDS)
            await asyncio.sleep(max(sleep_seconds, 1.0))
        except asyncio.CancelledError:
            logger.info("Elf travel scheduler stopped")
            raise
        except Exception:  # noqa: BLE001 - the loop must survive a failed attempt
            logger.exception("Elf travel: applying the location failed")
            await asyncio.sleep(MISSING_IMAGE_RETRY_SECONDS)


def _opening_applies(
    settings: ElfTravelSettings, assistant_id: Any, instant: datetime
) -> bool:
    return is_elf_travel_avatar(settings, assistant_id) and is_travel_month(
        instant, settings
    )


async def claim_elf_travel_opening(
    store: Any,
    context: Any,
    *,
    visitor_user_id: str,
    assistant_id: str,
    now: datetime | None = None,
) -> str | None:
    """Return the opening message once per visitor per travel-clock day.

    ``None`` when the avatar is not the Elf avatar, the month is not December,
    or the visitor has already been greeted by the Elf avatar today. A visitor
    who talked to the Elf avatar before being greeted is still greeted (Evan,
    2026-12-23).
    """
    settings = elf_travel_settings(context)
    instant = now or datetime.now(UTC)
    if not visitor_user_id or not _opening_applies(settings, assistant_id, instant):
        return None
    local_date = travel_clock_date(instant, settings).isoformat()
    opening_record = (
        await read_opening_record(store, visitor_user_id, assistant_id, local_date)
        or {}
    )
    if opening_record.get("opening_sent"):
        return None
    await write_opening_record(
        store,
        visitor_user_id,
        assistant_id,
        local_date,
        {
            **opening_record,
            "opening_sent": True,
            "thread_id": None,
            "claimed_at": instant.astimezone(UTC).isoformat(),
        },
    )
    return ELF_TRAVEL_OPENING_MESSAGE


async def record_elf_travel_turn(
    store: Any,
    context: Any,
    *,
    visitor_user_id: str,
    assistant_id: str,
    thread_id: str | None,
    thread_is_new: bool,
    now: datetime | None = None,
) -> str | None:
    """Record that the visitor talked to the Elf avatar today.

    Returns the opening message when the opening message was shown to the
    visitor today, has not been written to any thread yet, and the turn starts
    a new thread: the caller writes the opening message to the thread ahead of
    the message of the visitor. Returns ``None`` otherwise.
    """
    settings = elf_travel_settings(context)
    instant = now or datetime.now(UTC)
    if not visitor_user_id or not _opening_applies(settings, assistant_id, instant):
        return None
    local_date = travel_clock_date(instant, settings).isoformat()
    opening_record = await read_opening_record(
        store, visitor_user_id, assistant_id, local_date
    )
    if opening_record is None:
        await write_opening_record(
            store,
            visitor_user_id,
            assistant_id,
            local_date,
            {
                "opening_sent": False,
                "thread_id": thread_id,
                "engaged_at": instant.astimezone(UTC).isoformat(),
            },
        )
        return None
    if (
        opening_record.get("opening_sent")
        and not opening_record.get("thread_id")
        and thread_is_new
    ):
        await write_opening_record(
            store,
            visitor_user_id,
            assistant_id,
            local_date,
            {**opening_record, "thread_id": thread_id or "unknown"},
        )
        return ELF_TRAVEL_OPENING_MESSAGE
    return None


async def read_elf_location_section(
    store: Any,
    context: Any,
    *,
    creator_id: str,
    assistant_id: str,
    visitor_user_id: str | None = None,
    now: datetime | None = None,
) -> str:
    """Return the ``=== WHERE YOU ARE TODAY ===`` section, or an empty string.

    Built from the travel state without a model call. The section names the
    place applied to the portrait and the map pin, so the words of the Elf
    avatar always agree with the picture and the map.
    """
    from src.anubis.utils.store_cache import aget_through_cache

    settings = elf_travel_settings(context)
    if not is_elf_travel_avatar(settings, assistant_id) or not creator_id:
        return ""
    instant = now or datetime.now(UTC)
    try:
        travel_state = (
            store_item_value(
                await aget_through_cache(
                    store,
                    elf_travel_state_namespace(creator_id, assistant_id),
                    ELF_TRAVEL_STATE_KEY,
                )
            )
            or {}
        )
        location = (
            elf_travel_location_for(
                travel_state.get("applied_place_key") or SANTA_CLAUS_VILLAGE_PLACE_KEY
            )
            or SANTA_CLAUS_VILLAGE
        )
        travel_month = is_travel_month(instant, settings)
        opening_was_asked = False
        if travel_month and visitor_user_id:
            opening_record = await read_opening_record(
                store,
                visitor_user_id,
                assistant_id,
                travel_clock_date(instant, settings).isoformat(),
            )
            opening_was_asked = bool((opening_record or {}).get("opening_sent"))
        return build_elf_location_section(
            location,
            guessing_game_active=travel_month,
            opening_was_asked=opening_was_asked,
        )
    except Exception:  # noqa: BLE001 - the section is never worth a failed reply
        logger.debug("Elf travel: could not build the location section", exc_info=True)
        return ""


__all__ = [
    "ELF_TRAVEL_METADATA_KEY",
    "MISSING_IMAGE_RETRY_SECONDS",
    "STATUS_APPLIED",
    "STATUS_AVATAR_NOT_FOUND",
    "STATUS_DISABLED",
    "STATUS_MISSING_IMAGE",
    "STATUS_UNCHANGED",
    "apply_elf_location",
    "claim_elf_travel_opening",
    "merge_elf_avatar_metadata",
    "read_elf_avatar_record",
    "read_elf_location_section",
    "record_elf_travel_turn",
    "run_elf_travel_scheduler",
    "switch_portrait_to_place",
]
