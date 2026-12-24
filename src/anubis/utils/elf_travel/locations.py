"""The 22 places the Elf avatar can stand at: 21 wonders and Santa Claus Village.

Every place is plain data. The coordinates are decimal degrees (north and east
positive). The three hints of each place are written by hand and ordered from
vague to specific, so a hint in a conversation never costs a model call. The
scene description of each place is the part of the image prompt that names
what stands behind the Elf.

An ancient wonder that no longer stands is pinned at the historical site of
the ancient wonder, and the scene description asks for the ancient wonder as
the ancient wonder stood. The Aurora Borealis is a sky phenomenon without one
address, so the Aurora Borealis is pinned at Tromsø, Norway.
"""

from __future__ import annotations

from dataclasses import dataclass

WONDER_LIST_NEW = "seven_wonders_of_the_world"
WONDER_LIST_NATURAL = "seven_wonders_of_the_natural_world"
WONDER_LIST_ANCIENT = "seven_wonders_of_the_ancient_world"
WONDER_LIST_HOME = "home"

SANTA_CLAUS_VILLAGE_PLACE_KEY = "santa_claus_village"


@dataclass(frozen=True)
class ElfTravelLocation:
    """One place the Elf avatar can stand at."""

    place_key: str
    place_name: str
    country: str
    latitude: float
    longitude: float
    wonder_list: str
    scene_description: str
    hints: tuple[str, str, str]
    # Other names a person may say for the place; each one is a correct guess.
    accepted_guesses: tuple[str, ...]


SANTA_CLAUS_VILLAGE = ElfTravelLocation(
    place_key=SANTA_CLAUS_VILLAGE_PLACE_KEY,
    place_name="Santa Claus Village",
    country="Finland",
    latitude=66.5436,
    longitude=25.8472,
    wonder_list=WONDER_LIST_HOME,
    scene_description=(
        "Santa Claus Village in Rovaniemi, Finland, on a snowy evening: log "
        "cabins with warm lit windows, snow-covered spruce trees, strings of "
        "lights, and a dark blue polar sky"
    ),
    hints=(
        "Snow lies everywhere around me and the sun barely rises in December.",
        "I am standing right on the Arctic Circle, in the north of Europe.",
        "Reindeer live here, and children from all over the world send letters here.",
    ),
    accepted_guesses=(
        "Santa's Workshop",
        "Santa Claus's Workshop",
        "Santa's Village",
        "Santa's house",
        "Santa's home",
        "Rovaniemi",
        "Lapland",
    ),
)


ELF_TRAVEL_LOCATIONS: tuple[ElfTravelLocation, ...] = (
    # Seven Wonders of the World
    ElfTravelLocation(
        place_key="great_wall_of_china",
        place_name="Great Wall of China",
        country="China",
        latitude=40.4319,
        longitude=116.5704,
        wonder_list=WONDER_LIST_NEW,
        scene_description=(
            "the Great Wall of China at Mutianyu: a stone wall with watchtowers "
            "winding along green mountain ridges into the distance"
        ),
        hints=(
            "I am in Asia, high on a mountain ridge.",
            "Soldiers once walked along the top of the structure under my feet.",
            "The structure under my feet is a wall thousands of kilometres long.",
        ),
        accepted_guesses=(
            "the Great Wall",
            "the Chinese wall",
            "Mutianyu",
        ),
    ),
    ElfTravelLocation(
        place_key="chichen_itza",
        place_name="Chichén Itzá",
        country="Mexico",
        latitude=20.6843,
        longitude=-88.5678,
        wonder_list=WONDER_LIST_NEW,
        scene_description=(
            "Chichén Itzá in Yucatán, Mexico: the grey stone step-pyramid El "
            "Castillo on a wide green lawn under a bright sky"
        ),
        hints=(
            "I am in North America, in a warm place surrounded by jungle.",
            "The Maya people built the city around me.",
            "A step-pyramid called El Castillo stands behind me.",
        ),
        accepted_guesses=(
            "Chichen Itza",
            "El Castillo",
            "the Temple of Kukulcán",
            "the Mayan pyramid in Mexico",
        ),
    ),
    ElfTravelLocation(
        place_key="petra",
        place_name="Petra",
        country="Jordan",
        latitude=30.3285,
        longitude=35.4444,
        wonder_list=WONDER_LIST_NEW,
        scene_description=(
            "Petra in Jordan: the Treasury facade with columns carved directly "
            "into a rose-red sandstone cliff, seen from the canyon floor"
        ),
        hints=(
            "I am in a desert in the Middle East.",
            "I walked through a narrow canyon to get here.",
            "The building behind me was carved straight into a rose-red cliff.",
        ),
        accepted_guesses=(
            "the Treasury",
            "Al-Khazneh",
            "the rose city",
        ),
    ),
    ElfTravelLocation(
        place_key="machu_picchu",
        place_name="Machu Picchu",
        country="Peru",
        latitude=-13.1631,
        longitude=-72.5450,
        wonder_list=WONDER_LIST_NEW,
        scene_description=(
            "Machu Picchu in Peru: stone terraces and ruins of the Inca citadel "
            "on a ridge, with the steep green peak Huayna Picchu behind and "
            "clouds below"
        ),
        hints=(
            "I am in South America, high in the mountains.",
            "The Inca people built the stone city around me.",
            "The mountains around me are the Andes, and llamas walk on the terraces.",
        ),
        accepted_guesses=(
            "Macchu Pichu",
            "the lost city of the Incas",
            "the Inca city in Peru",
        ),
    ),
    ElfTravelLocation(
        place_key="christ_the_redeemer",
        place_name="Christ the Redeemer",
        country="Brazil",
        latitude=-22.9519,
        longitude=-43.2105,
        wonder_list=WONDER_LIST_NEW,
        scene_description=(
            "the Christ the Redeemer statue on Corcovado mountain in Rio de "
            "Janeiro, Brazil: the tall white statue with open arms against a "
            "blue sky, the city and the bay far below"
        ),
        hints=(
            "I am in South America, on top of a mountain above a big city.",
            "December is summer here, and people speak Portuguese.",
            "A giant white statue with open arms stands behind me.",
        ),
        accepted_guesses=(
            "Cristo Redentor",
            "the Jesus statue in Brazil",
            "Corcovado",
            "Rio de Janeiro",
        ),
    ),
    ElfTravelLocation(
        place_key="colosseum",
        place_name="Colosseum",
        country="Italy",
        latitude=41.8902,
        longitude=12.4922,
        wonder_list=WONDER_LIST_NEW,
        scene_description=(
            "the Colosseum in Rome, Italy: the huge oval stone amphitheatre "
            "with rows of arches, seen from the street in daylight"
        ),
        hints=(
            "I am in a very old city in Europe.",
            "Gladiators once fought inside the building behind me.",
            "The building behind me is a stone amphitheatre in Rome.",
        ),
        accepted_guesses=(
            "the Coliseum",
            "the Roman arena",
            "the Flavian Amphitheatre",
            "Rome",
        ),
    ),
    ElfTravelLocation(
        place_key="taj_mahal",
        place_name="Taj Mahal",
        country="India",
        latitude=27.1751,
        longitude=78.0421,
        wonder_list=WONDER_LIST_NEW,
        scene_description=(
            "the Taj Mahal in Agra, India: the white marble mausoleum with a "
            "great dome and four minarets, reflected in the long garden pool"
        ),
        hints=(
            "I am in South Asia.",
            "An emperor built the building behind me in memory of the wife of the emperor.",
            "The building behind me is white marble with one great dome and four towers.",
        ),
        accepted_guesses=(
            "the Taj",
            "Agra",
        ),
    ),
    # Seven Wonders of the Natural World
    ElfTravelLocation(
        place_key="aurora_borealis",
        place_name="Aurora Borealis",
        country="Norway",
        latitude=69.6492,
        longitude=18.9553,
        wonder_list=WONDER_LIST_NATURAL,
        scene_description=(
            "the Aurora Borealis over a snowy fjord near Tromsø, Norway: green "
            "and violet curtains of light across a starry sky above snow-covered "
            "mountains"
        ),
        hints=(
            "I am far in the north, and the air is very cold.",
            "The wonder I came to see is in the sky, not on the ground.",
            "Green ribbons of light are dancing above me.",
        ),
        accepted_guesses=(
            "the northern lights",
            "the polar lights",
            "Tromsø",
        ),
    ),
    ElfTravelLocation(
        place_key="grand_canyon",
        place_name="Grand Canyon",
        country="United States",
        latitude=36.1069,
        longitude=-112.1129,
        wonder_list=WONDER_LIST_NATURAL,
        scene_description=(
            "the Grand Canyon in Arizona, seen from the South Rim: layered red "
            "and orange rock walls dropping to the Colorado River far below"
        ),
        hints=(
            "I am in North America, in a dry place with red rock.",
            "A river spent millions of years carving the ground in front of me.",
            "I am on the rim of a canyon in Arizona more than a mile deep.",
        ),
        accepted_guesses=(
            "the Grand Canyon in Arizona",
            "the Colorado River canyon",
        ),
    ),
    ElfTravelLocation(
        place_key="great_barrier_reef",
        place_name="Great Barrier Reef",
        country="Australia",
        latitude=-18.2871,
        longitude=147.6992,
        wonder_list=WONDER_LIST_NATURAL,
        scene_description=(
            "the Great Barrier Reef off Queensland, Australia: a small white "
            "sand cay in clear turquoise water with coral gardens and bright "
            "fish visible under the surface"
        ),
        hints=(
            "I am in the Southern Hemisphere, and the weather is warm.",
            "The wonder around me is mostly under water.",
            "The wonder around me is the largest coral reef system on Earth.",
        ),
        accepted_guesses=(
            "the Barrier Reef",
            "the coral reef in Australia",
        ),
    ),
    ElfTravelLocation(
        place_key="harbor_of_rio_de_janeiro",
        place_name="Harbor of Rio de Janeiro",
        country="Brazil",
        latitude=-22.8167,
        longitude=-43.1500,
        wonder_list=WONDER_LIST_NATURAL,
        scene_description=(
            "the Harbor of Rio de Janeiro, Brazil: Guanabara Bay with Sugarloaf "
            "Mountain rising from blue water, small islands, and sailing boats"
        ),
        hints=(
            "I am beside the sea in South America.",
            "Granite peaks rise straight out of the water around me.",
            "One of the peaks beside the bay is called Sugarloaf Mountain.",
        ),
        accepted_guesses=(
            "Rio de Janeiro",
            "Rio",
            "Guanabara Bay",
            "Sugarloaf Mountain",
        ),
    ),
    ElfTravelLocation(
        place_key="mount_everest",
        place_name="Mount Everest",
        country="Nepal",
        latitude=27.9881,
        longitude=86.9250,
        wonder_list=WONDER_LIST_NATURAL,
        scene_description=(
            "Mount Everest seen from a rocky viewpoint in the Himalayas of "
            "Nepal: the snow-covered summit above glaciers, with prayer flags "
            "in the wind"
        ),
        hints=(
            "I am in Asia, and the air is thin and freezing.",
            "The mountains around me are the Himalayas.",
            "The peak behind me is the highest point on Earth.",
        ),
        accepted_guesses=(
            "Everest",
            "Sagarmatha",
            "Chomolungma",
            "the highest mountain in the world",
        ),
    ),
    ElfTravelLocation(
        place_key="paricutin",
        place_name="Parícutin",
        country="Mexico",
        latitude=19.4933,
        longitude=-102.2514,
        wonder_list=WONDER_LIST_NATURAL,
        scene_description=(
            "the Parícutin volcano in Michoacán, Mexico: a dark cinder cone "
            "rising above black lava fields and green farmland"
        ),
        hints=(
            "I am in North America, standing on black rock.",
            "The mountain behind me did not exist one hundred years ago.",
            "The mountain behind me is a volcano that grew out of a cornfield in 1943.",
        ),
        accepted_guesses=(
            "Paricutin",
            "the Paricutin volcano",
            "the volcano in the Mexican cornfield",
        ),
    ),
    ElfTravelLocation(
        place_key="victoria_falls",
        place_name="Victoria Falls",
        country="Zambia and Zimbabwe",
        latitude=-17.9243,
        longitude=25.8572,
        wonder_list=WONDER_LIST_NATURAL,
        scene_description=(
            "Victoria Falls on the border of Zambia and Zimbabwe: a very wide "
            "curtain of water plunging into a gorge, with a cloud of mist and a "
            "rainbow"
        ),
        hints=(
            "I am in Africa, and I am getting wet from mist.",
            "The local name of the wonder behind me means the smoke that thunders.",
            "The Zambezi River drops more than one hundred metres behind me.",
        ),
        accepted_guesses=(
            "Mosi-oa-Tunya",
            "the Zambezi waterfall",
        ),
    ),
    # Seven Wonders of the Ancient World
    ElfTravelLocation(
        place_key="great_pyramid_of_giza",
        place_name="Great Pyramid of Giza",
        country="Egypt",
        latitude=29.9792,
        longitude=31.1342,
        wonder_list=WONDER_LIST_ANCIENT,
        scene_description=(
            "the Great Pyramid of Giza in Egypt: the enormous limestone pyramid "
            "on desert sand under a clear sky"
        ),
        hints=(
            "I am in Africa, at the edge of a desert.",
            "The wonder behind me is the only ancient wonder still standing.",
            "A pharaoh named Khufu was buried inside the wonder behind me.",
        ),
        accepted_guesses=(
            "the pyramids",
            "the Egyptian pyramids",
            "the Pyramid of Khufu",
            "the Pyramid of Cheops",
            "Giza",
        ),
    ),
    ElfTravelLocation(
        place_key="hanging_gardens_of_babylon",
        place_name="Hanging Gardens of Babylon",
        country="Iraq",
        latitude=32.5364,
        longitude=44.4208,
        wonder_list=WONDER_LIST_ANCIENT,
        scene_description=(
            "the Hanging Gardens of Babylon as the ancient gardens are said to "
            "have stood: tall mud-brick terraces overflowing with trees, vines "
            "and waterfalls beside the Euphrates River"
        ),
        hints=(
            "I am in the Middle East, near a famous river.",
            "I travelled back in time to see a wonder nobody has ever found.",
            "The wonder around me is a garden growing on high terraces in an ancient city.",
        ),
        accepted_guesses=(
            "the Hanging Gardens",
            "Babylon",
        ),
    ),
    ElfTravelLocation(
        place_key="statue_of_zeus_at_olympia",
        place_name="Statue of Zeus at Olympia",
        country="Greece",
        latitude=37.6379,
        longitude=21.6300,
        wonder_list=WONDER_LIST_ANCIENT,
        scene_description=(
            "the Statue of Zeus at Olympia as the ancient statue stood: a giant "
            "seated figure of gold and ivory on a throne inside a Greek temple "
            "with tall columns"
        ),
        hints=(
            "I am in southern Europe, and I travelled back in time.",
            "The first Olympic Games were held in the town around me.",
            "A giant seated god made of gold and ivory is behind me.",
        ),
        accepted_guesses=(
            "the Zeus statue",
            "the Temple of Zeus",
            "Olympia",
        ),
    ),
    ElfTravelLocation(
        place_key="temple_of_artemis",
        place_name="Temple of Artemis",
        country="Turkey",
        latitude=37.9497,
        longitude=27.3639,
        wonder_list=WONDER_LIST_ANCIENT,
        scene_description=(
            "the Temple of Artemis at Ephesus as the ancient temple stood: a "
            "vast white marble temple with more than one hundred tall columns "
            "under a blue sky"
        ),
        hints=(
            "I am near the Aegean Sea, and I travelled back in time.",
            "The building behind me has more than one hundred marble columns.",
            "The building behind me is a temple for the Greek goddess of the hunt, at Ephesus.",
        ),
        accepted_guesses=(
            "the Artemision",
            "the Temple of Diana",
            "Ephesus",
        ),
    ),
    ElfTravelLocation(
        place_key="mausoleum_at_halicarnassus",
        place_name="Mausoleum at Halicarnassus",
        country="Turkey",
        latitude=37.0379,
        longitude=27.4241,
        wonder_list=WONDER_LIST_ANCIENT,
        scene_description=(
            "the Mausoleum at Halicarnassus as the ancient tomb stood: a tall "
            "white marble tomb with a colonnade, a stepped pyramid roof and a "
            "chariot statue on top, above a harbour town"
        ),
        hints=(
            "I am on a warm coast, and I travelled back in time.",
            "The building behind me is a tomb, and the word for a grand tomb comes from the king buried here.",
            "The king buried behind me was named Mausolus.",
        ),
        accepted_guesses=(
            "the Mausoleum",
            "the Tomb of Mausolus",
            "Halicarnassus",
            "Bodrum",
        ),
    ),
    ElfTravelLocation(
        place_key="colossus_of_rhodes",
        place_name="Colossus of Rhodes",
        country="Greece",
        latitude=36.4510,
        longitude=28.2278,
        wonder_list=WONDER_LIST_ANCIENT,
        scene_description=(
            "the Colossus of Rhodes as the ancient statue stood: a towering "
            "bronze statue of the sun god Helios beside the harbour entrance of "
            "Rhodes, with ancient ships on blue water"
        ),
        hints=(
            "I am on an island, and I travelled back in time.",
            "A bronze giant stands beside the harbour behind me.",
            "The bronze giant behind me shows the sun god Helios on a Greek island.",
        ),
        accepted_guesses=(
            "the Colossus",
            "the Helios statue",
            "Rhodes",
        ),
    ),
    ElfTravelLocation(
        place_key="lighthouse_of_alexandria",
        place_name="Lighthouse of Alexandria",
        country="Egypt",
        latitude=31.2139,
        longitude=29.8856,
        wonder_list=WONDER_LIST_ANCIENT,
        scene_description=(
            "the Lighthouse of Alexandria as the ancient lighthouse stood: a "
            "very tall three-tier stone tower with a fire at the top, on the "
            "island of Pharos beside the Mediterranean Sea"
        ),
        hints=(
            "I am beside the Mediterranean Sea, and I travelled back in time.",
            "The tower behind me guides ships into a harbour at night.",
            "The tower behind me stands in a city in Egypt named after Alexander the Great.",
        ),
        accepted_guesses=(
            "the Pharos",
            "the Alexandria lighthouse",
            "Alexandria",
        ),
    ),
)

ALL_ELF_TRAVEL_LOCATIONS: tuple[ElfTravelLocation, ...] = (
    SANTA_CLAUS_VILLAGE,
    *ELF_TRAVEL_LOCATIONS,
)

WONDER_PLACE_KEYS: tuple[str, ...] = tuple(
    location.place_key for location in ELF_TRAVEL_LOCATIONS
)

_LOCATION_BY_PLACE_KEY = {
    location.place_key: location for location in ALL_ELF_TRAVEL_LOCATIONS
}


def elf_travel_location_for(place_key: str | None) -> ElfTravelLocation | None:
    """Return the place with ``place_key``, or ``None`` for an unknown key."""
    return _LOCATION_BY_PLACE_KEY.get(str(place_key or ""))


__all__ = [
    "ALL_ELF_TRAVEL_LOCATIONS",
    "ELF_TRAVEL_LOCATIONS",
    "ElfTravelLocation",
    "SANTA_CLAUS_VILLAGE",
    "SANTA_CLAUS_VILLAGE_PLACE_KEY",
    "WONDER_LIST_ANCIENT",
    "WONDER_LIST_HOME",
    "WONDER_LIST_NATURAL",
    "WONDER_LIST_NEW",
    "WONDER_PLACE_KEYS",
    "elf_travel_location_for",
]
