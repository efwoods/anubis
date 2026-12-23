"""Where the Elf avatar is at a given instant. Pure functions, no storage.

The rule (Evan, 2026-12-23): during December the Elf avatar stands at one
random wonder each day while the travel clock shows daylight hours, and at
Santa Claus Village during the remaining hours. During every other month the
Elf avatar stays at Santa Claus Village. One clock serves every visitor for
now: the zone named by ``ELF_TRAVEL_TIME_ZONE`` (default ``America/New_York``,
so daylight saving follows the zone). A clock per visitor is future work.

Two aware datetimes sharing one ``ZoneInfo`` subtract by wall clock, so every
comparison across instants happens in UTC.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from src.anubis.utils.elf_travel.locations import (
    SANTA_CLAUS_VILLAGE_PLACE_KEY,
    WONDER_PLACE_KEYS,
)

DEFAULT_ELF_TRAVEL_TIME_ZONE = "America/New_York"
DEFAULT_ELF_TRAVEL_DAY_START_HOUR = 7
DEFAULT_ELF_TRAVEL_DAY_END_HOUR = 19
ELF_TRAVEL_MONTH = 12


@dataclass(frozen=True)
class ElfTravelSettings:
    """The Elf travel settings read from ``GlobalContext``."""

    enabled: bool
    assistant_id: str
    time_zone: ZoneInfo
    day_start_hour: int
    day_end_hour: int


def _hour_setting(raw_hour: Any, default_hour: int) -> int:
    try:
        hour = int(str(raw_hour).strip())
    except (TypeError, ValueError):
        return default_hour
    return hour if 0 <= hour <= 24 else default_hour


def elf_travel_settings(context: Any) -> ElfTravelSettings:
    """Build the Elf travel settings from ``GlobalContext`` fields."""
    zone_name = str(
        getattr(context, "elf_travel_time_zone", None) or DEFAULT_ELF_TRAVEL_TIME_ZONE
    ).strip()
    try:
        time_zone = ZoneInfo(zone_name)
    except Exception:  # noqa: BLE001 - an unknown zone name falls back to the default zone
        time_zone = ZoneInfo(DEFAULT_ELF_TRAVEL_TIME_ZONE)
    day_start_hour = _hour_setting(
        getattr(context, "elf_travel_day_start_hour", None),
        DEFAULT_ELF_TRAVEL_DAY_START_HOUR,
    )
    day_end_hour = _hour_setting(
        getattr(context, "elf_travel_day_end_hour", None),
        DEFAULT_ELF_TRAVEL_DAY_END_HOUR,
    )
    if day_end_hour <= day_start_hour:
        day_start_hour = DEFAULT_ELF_TRAVEL_DAY_START_HOUR
        day_end_hour = DEFAULT_ELF_TRAVEL_DAY_END_HOUR
    return ElfTravelSettings(
        enabled=str(getattr(context, "elf_travel_enabled", None) or "").upper()
        == "TRUE",
        assistant_id=str(getattr(context, "elf_travel_assistant_id", None) or "").strip(),
        time_zone=time_zone,
        day_start_hour=day_start_hour,
        day_end_hour=day_end_hour,
    )


def is_elf_travel_avatar(settings: ElfTravelSettings, assistant_id: Any) -> bool:
    """Whether ``assistant_id`` is the one avatar the Elf travel feature serves."""
    return bool(
        settings.enabled
        and settings.assistant_id
        and str(assistant_id or "").strip() == settings.assistant_id
    )


def travel_clock_moment(instant: datetime, settings: ElfTravelSettings) -> datetime:
    """Return ``instant`` on the travel clock."""
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=UTC)
    return instant.astimezone(settings.time_zone)


def travel_clock_date(instant: datetime, settings: ElfTravelSettings) -> date:
    """Return the calendar date of ``instant`` on the travel clock."""
    return travel_clock_moment(instant, settings).date()


def is_travel_month(instant: datetime, settings: ElfTravelSettings) -> bool:
    """Whether ``instant`` falls in December on the travel clock."""
    return travel_clock_moment(instant, settings).month == ELF_TRAVEL_MONTH


def is_travel_daylight(instant: datetime, settings: ElfTravelSettings) -> bool:
    """Whether ``instant`` falls in December daylight hours on the travel clock."""
    moment = travel_clock_moment(instant, settings)
    return (
        moment.month == ELF_TRAVEL_MONTH
        and settings.day_start_hour <= moment.hour < settings.day_end_hour
    )


def elf_place_key_at(
    instant: datetime, daily_place_key: str | None, settings: ElfTravelSettings
) -> str:
    """Return the key of the place where the Elf avatar stands at ``instant``."""
    if daily_place_key and is_travel_daylight(instant, settings):
        return daily_place_key
    return SANTA_CLAUS_VILLAGE_PLACE_KEY


def choose_daily_place_key(
    visited_place_keys: Iterable[str],
    *,
    random_source: random.Random | None = None,
) -> tuple[str, list[str]]:
    """Choose the wonder of a new day; return the wonder and the new visited list.

    A wonder is not repeated until every wonder has been visited. When every
    wonder has been visited the cycle starts again, and the wonder visited
    last is kept out of the first choice of the new cycle so the Elf avatar
    never stands at one wonder on two days in a row.
    """
    chooser = random_source or random
    visited = [key for key in visited_place_keys if key in WONDER_PLACE_KEYS]
    remaining = [key for key in WONDER_PLACE_KEYS if key not in visited]
    if not remaining:
        last_place_key = visited[-1] if visited else None
        visited = []
        remaining = [key for key in WONDER_PLACE_KEYS if key != last_place_key]
    daily_place_key = chooser.choice(remaining)
    return daily_place_key, [*visited, daily_place_key]


def next_transition_after(instant: datetime, settings: ElfTravelSettings) -> datetime:
    """Return the next instant (UTC) at which the place or the day can change.

    The transitions are the start of a travel-clock day (a new daily wonder,
    and the first and last day of December), the daylight start hour, and the
    daylight end hour.
    """
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=UTC)
    instant_utc = instant.astimezone(UTC)
    local_date = travel_clock_date(instant, settings)
    candidates: list[datetime] = []
    for day_offset in (0, 1, 2):
        day = local_date + timedelta(days=day_offset)
        for hour in (0, settings.day_start_hour, settings.day_end_hour):
            if hour >= 24:
                continue
            local_transition = datetime(
                day.year, day.month, day.day, hour, tzinfo=settings.time_zone
            )
            candidates.append(local_transition.astimezone(UTC))
    return min(candidate for candidate in candidates if candidate > instant_utc)


__all__ = [
    "DEFAULT_ELF_TRAVEL_DAY_END_HOUR",
    "DEFAULT_ELF_TRAVEL_DAY_START_HOUR",
    "DEFAULT_ELF_TRAVEL_TIME_ZONE",
    "ELF_TRAVEL_MONTH",
    "ElfTravelSettings",
    "choose_daily_place_key",
    "elf_place_key_at",
    "elf_travel_settings",
    "is_elf_travel_avatar",
    "is_travel_daylight",
    "is_travel_month",
    "next_transition_after",
    "travel_clock_date",
    "travel_clock_moment",
]
