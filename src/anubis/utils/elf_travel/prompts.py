"""Every fixed text of the Elf travel feature: no text here costs a model call.

``elf_at_place_prompt`` is the editing instruction sent with the original Elf
reference image to the xAI image-edit model. The opening message and the hint
chips are fixed wording chosen by Evan (2026-12-23). ``build_elf_location_section``
renders the ``=== WHERE YOU ARE TODAY ===`` section of the system prompt.
"""

from __future__ import annotations

from src.anubis.utils.elf_travel.locations import (
    SANTA_CLAUS_VILLAGE_PLACE_KEY,
    ElfTravelLocation,
)

ELF_TRAVEL_OPENING_MESSAGE = (
    "Can you guess where in the world I am? Look at the map for the answer! "
    "and try to guess by asking for hints and using my picture!"
)

ELF_TRAVEL_HINT_STARTERS: tuple[str, str, str] = (
    "Give me a hint about where you are!",
    "Is the place around you hot or cold?",
    "Which continent are you on today?",
)

ELF_TRAVEL_STARTERS_SOURCE = "elf_travel"

ELF_AT_PLACE_PROMPT_TEMPLATE = """
Place the character from the reference image at a new location: {scene_description}.
Keep the character exactly as the character appears in the reference image: the same face, the same proportions, the same outfit, the same colors, and the same art style.
Show the whole character in the foreground, sitting or standing naturally in the scene, looking toward the camera with a playful expression.
Show the location clearly behind the character so a viewer can recognize the location from the picture alone.
Lighting: {lighting}.
Do not add any text, caption, label, sign, logo, or watermark. Do not add other characters or people.
""".strip()

_DAYLIGHT_LIGHTING = "bright natural daylight that matches the location"
_NIGHT_SKY_LIGHTING = "a clear night sky, with soft light on the character so the character stays clearly visible"
_HOME_LIGHTING = "a cozy snowy evening, with warm light from the cabin windows on the character"

_NIGHT_SKY_PLACE_KEYS = frozenset({"aurora_borealis"})


def elf_at_place_prompt(location: ElfTravelLocation) -> str:
    """Return the image-edit instruction that puts the Elf at ``location``."""
    if location.place_key == SANTA_CLAUS_VILLAGE_PLACE_KEY:
        lighting = _HOME_LIGHTING
    elif location.place_key in _NIGHT_SKY_PLACE_KEYS:
        lighting = _NIGHT_SKY_LIGHTING
    else:
        lighting = _DAYLIGHT_LIGHTING
    return ELF_AT_PLACE_PROMPT_TEMPLATE.format(
        scene_description=location.scene_description, lighting=lighting
    )


ELF_LOCATION_SECTION_HEADER = "=== WHERE YOU ARE TODAY ==="

_GUESSING_GAME_SECTION_TEMPLATE = """
{header}
You are at {place_name} in {country} right now (latitude {latitude}, longitude {longitude}).
{arrival_line}
Your picture shows you at {place_name}, and the map shows the pin of your position.
You are playing a guessing game with the person: the person tries to guess where in the world you are.
{opening_line}
When the person asks for a hint, give exactly one hint in your own playful words. Give the hints in the order below, starting with the first hint the person has not heard in the conversation:
Hint 1: {hint_one}
Hint 2: {hint_two}
Hint 3: {hint_three}
After the third hint, tell the person to look at the map and at your picture.
Do not say the name "{place_name}" and do not say the name of the country before the person guesses correctly or says that the person gives up.
A guess is correct when the guess means the place where you are, even when the words differ from the name "{place_name}". Judge the meaning, not the spelling: ignore typing mistakes, capital letters, punctuation and a missing "the", and accept a nickname, a translation or a clear description of the place.
Each of these guesses is also correct: {accepted_guesses}.
When the person guesses correctly, say at once that the guess is right, say the name {place_name}, and share one fun fact about {place_name}. Never answer a correct guess with "close", "not quite" or another hint.
When the person names only the right country or the right continent, say that the person is right about that part and ask for the exact place.
When the person gives up, tell the person kindly that you are at {place_name} in {country} and share one fun fact. Do not say that the person guessed the place.
After the person has guessed {place_name} or has been told about {place_name}, the game for {place_name} is over: speak openly about {place_name} and do not give more hints. A different place guessed earlier in the conversation does not end the game for {place_name}.
When the person guesses wrongly, say kindly that the guess is wrong and offer the next hint.
When the person talks about another subject, answer the person normally; the guessing game never blocks another subject.
""".strip()

_AT_HOME_SECTION_TEMPLATE = """
{header}
You are at home at {place_name} in {country} right now (latitude {latitude}, longitude {longitude}).
You travel to one wonder of the world on each day of December, and you stay at {place_name} during every other month.
When the person asks where you are, say that you are at {place_name}.
""".strip()

_WONDER_ARRIVAL_LINE = "You arrived in the morning of today and you return to Santa Claus Village for the night."
_HOME_ARRIVAL_LINE = (
    "You have returned home from the trip of the day, and you travel to a new "
    "wonder of the world when the morning comes."
)
_OPENING_ASKED_LINE = (
    'You already opened the conversation of today by asking the person: "'
    + ELF_TRAVEL_OPENING_MESSAGE
    + '" Do not ask the same question again today.'
)
_OPENING_NOT_ASKED_LINE = (
    "You may invite the person to guess where you are when the invitation fits the conversation."
)


def build_elf_location_section(
    location: ElfTravelLocation,
    *,
    guessing_game_active: bool,
    opening_was_asked: bool = False,
) -> str:
    """Render the ``=== WHERE YOU ARE TODAY ===`` section for the Elf avatar.

    ``guessing_game_active`` is true during December. Outside December the
    section only says that the Elf avatar is at home.
    """
    coordinates = {
        "latitude": f"{location.latitude:.4f}",
        "longitude": f"{location.longitude:.4f}",
    }
    if not guessing_game_active:
        return _AT_HOME_SECTION_TEMPLATE.format(
            header=ELF_LOCATION_SECTION_HEADER,
            place_name=location.place_name,
            country=location.country,
            **coordinates,
        )
    return _GUESSING_GAME_SECTION_TEMPLATE.format(
        header=ELF_LOCATION_SECTION_HEADER,
        place_name=location.place_name,
        country=location.country,
        arrival_line=(
            _HOME_ARRIVAL_LINE
            if location.place_key == SANTA_CLAUS_VILLAGE_PLACE_KEY
            else _WONDER_ARRIVAL_LINE
        ),
        opening_line=_OPENING_ASKED_LINE if opening_was_asked else _OPENING_NOT_ASKED_LINE,
        hint_one=location.hints[0],
        hint_two=location.hints[1],
        hint_three=location.hints[2],
        accepted_guesses="; ".join(location.accepted_guesses),
        **coordinates,
    )


__all__ = [
    "ELF_AT_PLACE_PROMPT_TEMPLATE",
    "ELF_LOCATION_SECTION_HEADER",
    "ELF_TRAVEL_HINT_STARTERS",
    "ELF_TRAVEL_OPENING_MESSAGE",
    "ELF_TRAVEL_STARTERS_SOURCE",
    "build_elf_location_section",
    "elf_at_place_prompt",
]
