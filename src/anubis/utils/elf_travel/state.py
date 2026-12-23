"""Store records of the Elf travel feature. Every record is written ``index=False``.

``(creator_id, assistant_id, "elf_travel_location")``
    key ``<place_key>``: the coordinates of one generated place image and the
    ``namespace_filename`` of the portrait candidate holding the place image.
    key ``base_reference``: the original reference image of the Elf avatar,
    saved before the first switch, so every place image is generated from the
    original Elf and never from a place image.

``(creator_id, assistant_id, "elf_travel_state")`` key ``current``
    The wonder of the day, the wonders already visited, the place applied to
    the portrait and the map pin, and the conversation starters the Elf avatar
    held before the hint chips replaced the conversation starters.

``(visitor_user_id, assistant_id, "elf_travel_opening")`` key ``<local date>``
    One record per visitor per travel-clock day: the visitor has been greeted
    with the opening question, or has already talked to the Elf avatar, on the
    day named by the key.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from src.anubis.utils.store_cache import invalidate_store_cache_entry

logger = logging.getLogger(__name__)

ELF_TRAVEL_LOCATION_NAMESPACE_CATEGORY = "elf_travel_location"
ELF_TRAVEL_STATE_NAMESPACE_CATEGORY = "elf_travel_state"
ELF_TRAVEL_OPENING_NAMESPACE_CATEGORY = "elf_travel_opening"
ELF_TRAVEL_STATE_KEY = "current"
ELF_TRAVEL_BASE_REFERENCE_KEY = "base_reference"
ELF_TRAVEL_NAMESPACE_FILENAME_PREFIX = "elf_travel_"


def place_namespace_filename(place_key: str) -> str:
    """Return the ``namespace_filename`` of the portrait candidate of one place."""
    return f"{ELF_TRAVEL_NAMESPACE_FILENAME_PREFIX}{place_key}"


def elf_travel_location_namespace(creator_id: str, assistant_id: str) -> tuple[str, str, str]:
    """Return the namespace of the generated place records."""
    return (creator_id, assistant_id, ELF_TRAVEL_LOCATION_NAMESPACE_CATEGORY)


def elf_travel_state_namespace(creator_id: str, assistant_id: str) -> tuple[str, str, str]:
    """Return the namespace of the travel state record."""
    return (creator_id, assistant_id, ELF_TRAVEL_STATE_NAMESPACE_CATEGORY)


def elf_travel_opening_namespace(
    visitor_user_id: str, assistant_id: str
) -> tuple[str, str, str]:
    """Return the namespace of the opening records of one visitor."""
    return (visitor_user_id, assistant_id, ELF_TRAVEL_OPENING_NAMESPACE_CATEGORY)


def store_item_value(item: Any) -> dict[str, Any] | None:
    """Return the value of a store item as a dictionary, or ``None``."""
    if item is None:
        return None
    value = getattr(item, "value", None)
    if value is None and isinstance(item, dict):
        value = item.get("value")
    return dict(value) if isinstance(value, dict) else None


async def _read(store: Any, namespace: tuple[str, ...], key: str) -> dict[str, Any] | None:
    try:
        return store_item_value(await store.aget(namespace, key))
    except Exception:  # noqa: BLE001 - a failed read is treated as a missing record
        logger.debug("Elf travel store read failed for %s/%s", namespace, key, exc_info=True)
        return None


async def _write(
    store: Any, namespace: tuple[str, ...], key: str, value: dict[str, Any]
) -> None:
    await store.aput(namespace, key, value, index=False)
    invalidate_store_cache_entry(namespace, key)


async def read_location_record(
    store: Any, creator_id: str, assistant_id: str, place_key: str
) -> dict[str, Any] | None:
    """Return the stored record of one generated place image."""
    return await _read(
        store, elf_travel_location_namespace(creator_id, assistant_id), place_key
    )


async def write_location_record(
    store: Any, creator_id: str, assistant_id: str, place_key: str, record: dict[str, Any]
) -> None:
    """Store the record of one generated place image."""
    await _write(
        store, elf_travel_location_namespace(creator_id, assistant_id), place_key, record
    )


async def read_base_reference(
    store: Any, creator_id: str, assistant_id: str
) -> dict[str, Any] | None:
    """Return the saved original reference image value of the Elf avatar."""
    base_reference = await _read(
        store,
        elf_travel_location_namespace(creator_id, assistant_id),
        ELF_TRAVEL_BASE_REFERENCE_KEY,
    )
    if not base_reference or not str(base_reference.get("reference_image_data") or ""):
        return None
    return base_reference


async def write_base_reference(
    store: Any, creator_id: str, assistant_id: str, reference_value: dict[str, Any]
) -> None:
    """Save the original reference image value of the Elf avatar."""
    await _write(
        store,
        elf_travel_location_namespace(creator_id, assistant_id),
        ELF_TRAVEL_BASE_REFERENCE_KEY,
        {**reference_value, "saved_at": datetime.now(UTC).isoformat()},
    )


async def read_travel_state(
    store: Any, creator_id: str, assistant_id: str
) -> dict[str, Any]:
    """Return the travel state record, or an empty dictionary."""
    return (
        await _read(
            store, elf_travel_state_namespace(creator_id, assistant_id), ELF_TRAVEL_STATE_KEY
        )
        or {}
    )


async def write_travel_state(
    store: Any, creator_id: str, assistant_id: str, travel_state: dict[str, Any]
) -> None:
    """Store the travel state record."""
    await _write(
        store,
        elf_travel_state_namespace(creator_id, assistant_id),
        ELF_TRAVEL_STATE_KEY,
        {**travel_state, "updated_at": datetime.now(UTC).isoformat()},
    )


async def read_opening_record(
    store: Any, visitor_user_id: str, assistant_id: str, local_date: str
) -> dict[str, Any] | None:
    """Return the opening record of one visitor for one travel-clock day."""
    return await _read(
        store, elf_travel_opening_namespace(visitor_user_id, assistant_id), local_date
    )


async def write_opening_record(
    store: Any,
    visitor_user_id: str,
    assistant_id: str,
    local_date: str,
    record: dict[str, Any],
) -> None:
    """Store the opening record of one visitor for one travel-clock day."""
    await _write(
        store,
        elf_travel_opening_namespace(visitor_user_id, assistant_id),
        local_date,
        record,
    )


__all__ = [
    "ELF_TRAVEL_BASE_REFERENCE_KEY",
    "ELF_TRAVEL_LOCATION_NAMESPACE_CATEGORY",
    "ELF_TRAVEL_NAMESPACE_FILENAME_PREFIX",
    "ELF_TRAVEL_OPENING_NAMESPACE_CATEGORY",
    "ELF_TRAVEL_STATE_KEY",
    "ELF_TRAVEL_STATE_NAMESPACE_CATEGORY",
    "elf_travel_location_namespace",
    "elf_travel_opening_namespace",
    "elf_travel_state_namespace",
    "place_namespace_filename",
    "read_base_reference",
    "read_location_record",
    "read_opening_record",
    "read_travel_state",
    "store_item_value",
    "write_base_reference",
    "write_location_record",
    "write_opening_record",
    "write_travel_state",
]
