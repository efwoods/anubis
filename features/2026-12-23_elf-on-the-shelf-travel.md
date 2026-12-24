# generate images of the elf on the shelf appearing in different parts of the world. Ask the user, can you guess where I am?

New image is generated.
new location is updated.
this is during each day of the month of December. (uses grok imagine and reference image to create an image of elf in the shelf in a random location after a random item from a list of places has been selected. the list of places are the 7 wonders of the world and 7 wonders of the natural world.)

# Seven Wonders of the Natural World

• Aurora Borealis (Arctic regions): Sky phenomenon caused by solar particles colliding with Earth's upper atmosphere.
• Grand Canyon (Arizona, USA): Steep-sided gorge carved by the Colorado River, stretching over 446 km long and more than 1.8 km deep.
• Great Barrier Reef (Queensland, Australia): World's largest coral reef system, spanning well over 2,300 km.
• Harbor of Rio de Janeiro (Brazil): Guanabara Bay, framed by granite peaks and dotted with islands.
• Mount Everest (Nepal / Tibet): Earth's highest peak at 8,848.86 meters above sea level.
• Parícutin (Michoacán, Mexico): Volcano that famously erupted from a cornfield in 1943.
• Victoria Falls (Zambia / Zimbabwe): Massive waterfall system roughly 1.7 km wide with a 108-meter drop.

# Seven Wonders of the World

Great Wall of China (China) – A massive network of walls, forts, and watchtowers built across centuries, starting as early as the 7th century BC.
Chichén Itzá (Mexico) – A major Maya city in the Yucatán famous for its step-pyramid, El Castillo.
Petra (Jordan) – An ancient Nabataean city with facades carved directly into rose-red sandstone cliffs.
Machu Picchu (Peru) – A 15th-century Inca citadel high in the Andes.
Christ the Redeemer (Brazil) – An Art Deco statue overlooking Rio de Janeiro, completed in 1931.
Colosseum (Italy) – Rome's massive stone amphitheater, completed in AD 80.
Taj Mahal (India) – A white marble mausoleum in Agra built by Mughal emperor Shah Jahan.

# Seven Wonders of the Ancient World

• Great Pyramid of Giza (Egypt)
• Hanging Gardens of Babylon (Mesopotamia/Iraq)
• Statue of Zeus at Olympia (Greece)
• Temple of Artemis (Turkey)
• Mausoleum of Halicarnassus (Turkey)
• Colossus of Rhodes (Greece)
• Lighthouse of Alexandria (Egypt)

# Santa Claus Village: 66.5436° N, 25.8472° E pinpoint Santa Claus Village (original location during non-december years)

# Specification:

Each location needs to generate an image using the reference image of elf on the shelf and the location.
All locations (images and corresponding coordinates) should be initially generated and stored.
The random daily location should be updated only during the month of December (any year) (elf of on the shelf goes back to the north pole during non-daylight hours which is the Santa Claus Village: Santa Claus Village: 66.5436° N, 25.8472° E; This is also where the elf is located during every other month of the year.)
A random daily location is chosen and updated every day. This updates the reference image that is used and the geo-located coordinates of the elf. Please create a reference image for the Santa Claus Village with elf-on-the-shelf as well.

# Decisions (Evan, 2026-12-23) and what was built

- 22 places: the Seven Wonders of the World, the Seven Wonders of the Natural World, the Seven Wonders of the Ancient World, and Santa Claus Village. An ancient wonder that no longer stands is drawn as the ancient wonder stood and pinned at the historical site. The Aurora Borealis is pinned at Tromsø, Norway (69.6492, 18.9553).
- One avatar only: `7312b6f8-2d8e-4917-bf69-aed939e1aef8`, named by `ELF_TRAVEL_ASSISTANT_ID`.
- One clock for every visitor for now: `America/New_York` (`ELF_TRAVEL_TIME_ZONE`), daylight 07:00 to 19:00 (`ELF_TRAVEL_DAY_START_HOUR`, `ELF_TRAVEL_DAY_END_HOUR`). A clock per visitor location is future work.
- The image and the map pin change together and the pin is live.
- The opening message, once per visitor per day, the first time the visitor selects the Elf avatar or starts a new conversation: "Can you guess where in the world I am? Look at the map for the answer! and try to guess by asking for hints and using my picture!". A visitor who talked to the Elf avatar before being greeted is still greeted.
- In December the conversation suggestions of the Elf avatar are three hint requests.

Code: `src/anubis/utils/elf_travel/`, `scripts/bootstrap_elf_travel_locations.py`, `tests/unit_tests/test_elf_travel.py`; frontend `src/services/elfTravelOpening.js`. See the "Elf travel" section of `CLAUDE.md`.

Not built: a clock per visitor location; a picture of the Elf avatar on the way between two places; a reveal of the wonder of the previous day.
