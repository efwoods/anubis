"""Create the 22 place images of the Elf avatar, once.

For each place of ``src/anubis/utils/elf_travel/locations.py`` (21 wonders and
Santa Claus Village) the script sends the ORIGINAL reference image of the Elf
avatar and one editing instruction to the xAI image-edit model, analyses the
returned picture as a portrait once, and stores the picture as a portrait
candidate of the avatar together with the decimal-degree coordinates of the
place. The original reference image is saved before anything else, so a later
run still starts from the original Elf and never from a place image.

The script is idempotent: a place that already has a stored image is skipped
unless ``--force`` is given. The running API moves the Elf avatar to the right
place within fifteen minutes of the images existing (and on every restart),
when ``ELF_TRAVEL_ENABLED=TRUE`` and ``ELF_TRAVEL_ASSISTANT_ID`` name the avatar.

Run inside the API container (the store URI names ``host.docker.internal``):

    docker exec anubis-langgraph-api-dev-1 python scripts/bootstrap_elf_travel_locations.py \
        --assistant-id 7312b6f8-2d8e-4917-bf69-aed939e1aef8 --dry-run

    --dry-run            print the places to generate and the projected price; call no model
    --only <place_key>   generate one place (repeatable)
    --force              generate a place again even when an image is stored
    --save-directory D   also write each generated picture to directory D for review
    --xai-api-key KEY    bearer key of the xAI API, for a machine where XAI_API_KEY is not set
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import UTC, datetime
from uuid import uuid4

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

from src.anubis.utils.context import GlobalContext  # noqa: E402
from src.anubis.utils.elf_travel.locations import (  # noqa: E402
    ALL_ELF_TRAVEL_LOCATIONS,
    ElfTravelLocation,
    elf_travel_location_for,
)
from src.anubis.utils.elf_travel.prompts import elf_at_place_prompt  # noqa: E402
from src.anubis.utils.elf_travel.state import (  # noqa: E402
    ELF_TRAVEL_NAMESPACE_FILENAME_PREFIX,
    place_namespace_filename,
    read_base_reference,
    read_location_record,
    read_travel_state,
    write_base_reference,
    write_location_record,
)


def parse_arguments() -> argparse.Namespace:
    """Read the command-line arguments of the bootstrap script."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--assistant-id", required=True, help="The Elf avatar.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", action="append", default=[], metavar="PLACE_KEY")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--save-directory", default=None)
    parser.add_argument(
        "--xai-api-key",
        default=None,
        metavar="KEY",
        help="Bearer key of the xAI API. Takes precedence over XAI_API_KEY.",
    )
    return parser.parse_args()


def selected_locations(only_place_keys: list[str]) -> list[ElfTravelLocation]:
    """Return the places named by ``--only``, or all 22 places."""
    if not only_place_keys:
        return list(ALL_ELF_TRAVEL_LOCATIONS)
    locations = []
    for place_key in only_place_keys:
        location = elf_travel_location_for(place_key)
        if location is None:
            known_place_keys = ", ".join(
                known.place_key for known in ALL_ELF_TRAVEL_LOCATIONS
            )
            raise SystemExit(f"Unknown place key {place_key}. Known: {known_place_keys}")
        locations.append(location)
    return locations


def _document_metadata(document_json: object) -> dict:
    if not isinstance(document_json, dict):
        return {}
    kwargs = document_json.get("kwargs")
    metadata = kwargs.get("metadata") if isinstance(kwargs, dict) else None
    return metadata if isinstance(metadata, dict) else {}


async def resolve_base_reference(store, creator_id: str, assistant_id: str) -> dict:
    """Return the original reference image value, saving the value on the first run."""
    from src.anubis.utils.media_generation.reference_image import read_reference_image

    base_reference = await read_base_reference(store, creator_id, assistant_id)
    if base_reference is not None:
        return base_reference
    current_reference = await read_reference_image(store, creator_id, assistant_id)
    if current_reference is None:
        raise SystemExit(
            f"Avatar {assistant_id} has no reference image. Upload the Elf "
            "reference image first."
        )
    current_namespace_filename = str(
        _document_metadata(current_reference.get("document")).get("namespace_filename")
        or ""
    )
    if current_namespace_filename.startswith(ELF_TRAVEL_NAMESPACE_FILENAME_PREFIX):
        raise SystemExit(
            "The active reference image is already a place image and no original "
            "reference image was saved. Restore the original Elf reference image, "
            "then run the script again."
        )
    await write_base_reference(store, creator_id, assistant_id, current_reference)
    print("Saved the original reference image of the Elf avatar.")
    return current_reference


async def generate_place(
    store,
    pool,
    global_context: GlobalContext,
    *,
    creator_id: str,
    assistant_id: str,
    location: ElfTravelLocation,
    base_image_data_uri: str,
    save_directory: str | None,
) -> None:
    """Generate, analyse and store the picture of the Elf at one place."""
    from src.anubis.utils.billing.metering import persist_api_metrics_row
    from src.anubis.utils.media_generation import xai_client
    from src.anubis.utils.media_generation.portrait_candidates import (
        portrait_key_for_image,
        store_portrait_candidate,
    )
    from src.anubis.utils.media_generation.reference_subject import (
        assessment_store_fields,
        classify_reference_subject,
    )
    from src.subgraphs.process_media_graph.utils.utility import (
        extract_personality_from_image,
    )

    prompt = elf_at_place_prompt(location)
    generation = await xai_client.edit_image(
        global_context, reference_image_data_uri=base_image_data_uri, prompt=prompt
    )
    try:
        await persist_api_metrics_row(
            pool,
            inference_type="image_generation",
            cost_usd=float(global_context.xai_image_cost_per_image_usd or 0.0),
            user_id=creator_id,
            assistant_id=assistant_id,
            model_name=generation["model"],
        )
    except Exception as metrics_error:  # noqa: BLE001 - the picture is still kept
        print(f"  could not record the image_generation cost: {metrics_error}")

    place_image_data_uri = xai_client._data_uri(
        generation["mime_type"], generation["bytes"]
    )
    namespace_filename = place_namespace_filename(location.place_key)
    extension = "png" if "png" in generation["mime_type"] else "jpg"
    filename = f"{namespace_filename}.{extension}"
    if save_directory:
        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, filename), "wb") as picture_file:
            picture_file.write(generation["bytes"])

    reference_document = await extract_personality_from_image(
        image_data=place_image_data_uri,
        filename=filename,
        store=store,
        user_id=creator_id,
        assistant_id=assistant_id,
        context=global_context,
        reference_image=True,
    )
    reference_document.metadata.update(
        {
            "user_id": creator_id,
            "assistant_id": assistant_id,
            "created_at": datetime.now(tz=UTC).isoformat(),
            "processing_task_id": str(uuid4()),
            "reference_image": True,
            "filename": filename,
            "analysis_acceptable": True,
            "namespace_filename": namespace_filename,
            "elf_travel_place_key": location.place_key,
        }
    )
    assessment_fields = assessment_store_fields(
        await classify_reference_subject(place_image_data_uri, global_context)
    )
    await store_portrait_candidate(
        store,
        user_id=creator_id,
        assistant_id=assistant_id,
        namespace_filename=namespace_filename,
        filename=filename,
        image_data_uri=place_image_data_uri,
        reference_document_json=reference_document.to_json(),
        assessment_fields=assessment_fields,
    )
    await write_location_record(
        store,
        creator_id,
        assistant_id,
        location.place_key,
        {
            "place_key": location.place_key,
            "place_name": location.place_name,
            "country": location.country,
            "latitude": location.latitude,
            "longitude": location.longitude,
            "wonder_list": location.wonder_list,
            "namespace_filename": namespace_filename,
            "portrait_key": portrait_key_for_image(place_image_data_uri),
            "prompt": prompt,
            "vendor": "xai",
            "vendor_model": generation["model"],
            "vendor_request_id": generation.get("request_id"),
            "generated_at": datetime.now(tz=UTC).isoformat(),
        },
    )


async def bootstrap(arguments: argparse.Namespace) -> int:
    """Generate and store every missing place image; return the exit code."""
    import psycopg
    from langgraph.store.base import IndexConfig
    from langgraph.store.postgres import AsyncPostgresStore
    from psycopg_pool import AsyncConnectionPool

    from src.anubis.utils.elf_travel.service import switch_portrait_to_place
    from src.anubis.utils.media_generation import xai_client

    xai_api_key_argument = (arguments.xai_api_key or "").strip()
    if xai_api_key_argument:
        # Every GlobalContext built during the run reads XAI_API_KEY from the
        # process environment, so the key of the command line is placed there.
        os.environ["XAI_API_KEY"] = xai_api_key_argument
    global_context = GlobalContext()
    if not arguments.dry_run and not str(global_context.xai_api_key or "").strip():
        raise SystemExit(
            "No xAI API key: pass --xai-api-key KEY or set XAI_API_KEY."
        )
    assistant_id = arguments.assistant_id.strip()
    locations = selected_locations(arguments.only)

    with psycopg.connect(
        global_context.async_postgres_store_uri, autocommit=True, connect_timeout=15
    ) as connection:
        row = connection.execute(
            "select metadata->>'user_id', name from assistant where assistant_id::text = %s",
            (assistant_id,),
        ).fetchone()
    if row is None or not row[0]:
        raise SystemExit(f"No avatar with assistant_id {assistant_id}")
    creator_id, avatar_name = row[0], row[1]
    print(f"Avatar: {avatar_name} ({assistant_id})")

    image_price = float(global_context.xai_image_cost_per_image_usd or 0.0)
    failed_place_keys: list[tuple[str, str]] = []
    generated_place_keys: list[str] = []

    async with AsyncPostgresStore.from_conn_string(
        global_context.async_postgres_store_uri,
        index=IndexConfig(
            dims=640,
            embed="huggingface:" + global_context.embedding_model,
            fields=["document.kwargs.page_content"],
        ),
    ) as store:
        pending_locations = []
        for location in locations:
            stored_record = await read_location_record(
                store, creator_id, assistant_id, location.place_key
            )
            if stored_record and not arguments.force:
                print(f"  stored already, skipped: {location.place_key}")
                continue
            pending_locations.append(location)

        print(
            f"{len(pending_locations)} place image(s) to generate; projected price "
            f"${len(pending_locations) * image_price:.2f} for the images "
            f"(${image_price:.3f} each), plus two vision calls per image for the "
            "portrait analysis."
        )
        if arguments.dry_run:
            for location in pending_locations:
                print(
                    f"  would generate: {location.place_key} "
                    f"({location.latitude}, {location.longitude})"
                )
            return 0
        if not pending_locations:
            return 0

        base_reference = await resolve_base_reference(store, creator_id, assistant_id)
        base_image_data_uri = str(base_reference["reference_image_data"])

        async with AsyncConnectionPool(
            conninfo=global_context.async_postgres_store_uri,
            min_size=1,
            max_size=2,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        ) as pool:
            for location in pending_locations:
                print(f"  generating: {location.place_key} ...", flush=True)
                try:
                    await generate_place(
                        store,
                        pool,
                        global_context,
                        creator_id=creator_id,
                        assistant_id=assistant_id,
                        location=location,
                        base_image_data_uri=base_image_data_uri,
                        save_directory=arguments.save_directory,
                    )
                except xai_client.XaiGenerationError as generation_error:
                    error_code, reason = xai_client.failure_reason(
                        str(generation_error), "still"
                    )
                    failed_place_keys.append((location.place_key, reason))
                    print(f"    failed: {reason}")
                    if error_code in xai_client.STOP_RUN_ERROR_CODES:
                        print("    stopping: every further call would fail the same way.")
                        break
                    continue
                except Exception as place_error:  # noqa: BLE001 - continue with the next place
                    failed_place_keys.append((location.place_key, str(place_error)))
                    print(f"    failed: {place_error}")
                    continue
                generated_place_keys.append(location.place_key)

            # A place generated again while the Elf avatar stands at the place:
            # the active reference image is replaced at once.
            travel_state = await read_travel_state(store, creator_id, assistant_id)
            applied_place_key = travel_state.get("applied_place_key")
            if applied_place_key in generated_place_keys:
                await switch_portrait_to_place(
                    store,
                    creator_id=creator_id,
                    assistant_id=assistant_id,
                    location=elf_travel_location_for(applied_place_key),
                )
                print(f"Replaced the active reference image ({applied_place_key}).")

    print(f"Generated {len(generated_place_keys)} place image(s).")
    if failed_place_keys:
        print("Failed places (run the script again for the failed places):")
        for place_key, reason in failed_place_keys:
            print(f"  {place_key}: {reason}")
        return 1
    print(
        "Set ELF_TRAVEL_ENABLED=TRUE and ELF_TRAVEL_ASSISTANT_ID, then restart the "
        "API (or wait at most fifteen minutes when the API already runs with both)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(bootstrap(parse_arguments())))
