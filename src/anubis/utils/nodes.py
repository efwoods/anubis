import asyncio
import contextvars
import logging
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.runtime import Runtime

from src.anubis.utils.billing.system_prompt_estimate_cache import (
    record_system_prompt_token_estimate,
)
from src.anubis.utils.client_harvest_turns import (
    conversation_suggestion_harvest_system_instruction,
    identity_retrieval_query_for_suggestion_harvest,
    is_conversation_suggestion_harvest_text,
)
from src.anubis.utils.classes.DynamicPromptBuilder import DynamicPromptBuilder
from src.anubis.utils.classes.ImageDescriptionClass import ImageDescriptionClass
from src.anubis.utils.context import AssistantContext, GlobalContext, UserContext
from src.anubis.utils.geo import geo_location_of, render_avatar_place_section
from src.anubis.utils.organization_links import (
    organization_links_from_identity,
    render_organization_links_section,
)
from src.anubis.utils.learning.bulk_learning import mark_thread_pending
from src.anubis.utils.learning.engagement import record_engagement
from src.anubis.utils.learning.feedback import retrieve_learning_sections
from src.anubis.utils.learning.sentiment import (
    classify_user_message_sentiment,
    message_text,
    render_immediate_sentiment,
    update_current_conversation_sentiment,
)
from src.anubis.utils.state import GlobalState
from src.anubis.utils.psycho.current_emotion import (
    read_current_emotion_text,
    refresh_current_emotion,
)
from src.anubis.utils.psycho.profile import read_profile_text
from src.anubis.utils.store_cache import aget_through_cache
from src.anubis.utils.utility import (
    merge_dedup_threshold_documents,
    reduce_docs,
)

logger = logging.getLogger(__name__)

# ``nodes.py`` → ``utils`` → ``anubis`` → ``src`` → repo root
_PROJECT_ROOT = Path(__file__).resolve().parents[3]

_DEV_SYSTEM_PROMPT_PATH = _PROJECT_ROOT / "system_prompt.txt"


def _global_context_from_runtime(runtime) -> GlobalContext:
    """Resolve ``GlobalContext`` from a LangGraph or tool runtime."""
    ctx = getattr(runtime, "context", None)
    if isinstance(ctx, GlobalContext):
        return ctx
    return GlobalContext()


def _write_dev_system_prompt(system_message_str: str, runtime) -> None:
    """Dump the built system prompt when ``DEV=TRUE`` (dev-only debugging aid)."""
    context = _global_context_from_runtime(runtime)
    logger.info(f"context.dev: {context.dev}")
    if context.dev.upper() == "TRUE":
        logger.info("context.dev == TRUE: Writing dev system prompt")
    else:
        logger.info("context.dev == FALSE: system prompt is not being written")

    if context.dev.upper() != "TRUE":
        return
    try:
        _DEV_SYSTEM_PROMPT_PATH.write_text(system_message_str, encoding="utf-8")
    except OSError as write_error:
        # This dump exists to be read by a developer; it is not part of
        # answering the user. Letting it raise took down the whole turn — the
        # run died mid-stream and the client saw a reply that simply stopped.
        # A container writing through a bind mount hits this routinely: the
        # file is owned by another user on the host, and the write is refused.
        logger.warning(
            "Could not write the dev system prompt to %s: %s",
            _DEV_SYSTEM_PROMPT_PATH,
            write_error,
        )
        return
    logger.info("dev system prompt written to: %s", _DEV_SYSTEM_PROMPT_PATH)


def _resolve_user_timezone(tz_name: str | None):
    """Resolve a client-supplied IANA timezone name to a ``tzinfo``.

    The frontend sends the browser's IANA zone (e.g. ``"America/New_York"`` from
    ``st.context.timezone``) so the system clock injected into the prompt reflects
    the user's local time regardless of where the server runs. Falls back to UTC
    when the value is missing or not a recognized zone.
    """
    if not tz_name:
        return UTC
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("Unknown user timezone %r; falling back to UTC", tz_name)
        return UTC


def _image_url_from_content_block(block: dict) -> str | None:
    """Resolve image URL from LangChain or OpenAI-style multimodal blocks."""
    if not isinstance(block, dict):
        return None
    t = block.get("type")
    if t == "input_image":
        u = block.get("image_url")
        return u if isinstance(u, str) else None
    if t == "image_url":
        iu = block.get("image_url")
        if isinstance(iu, dict):
            u = iu.get("url")
            return u if isinstance(u, str) else None
        if isinstance(iu, str):
            return iu
    return None


def _text_from_content_block(block: dict) -> str | None:
    if not isinstance(block, dict):
        return None
    t = block.get("type")
    if t in ("text", "input_text"):
        tx = block.get("text")
        return tx if isinstance(tx, str) else None
    return None


def _stream_writer_or_noop():
    """The run's stream writer, or a no-op outside a streamed run."""
    try:
        return get_stream_writer()
    except Exception:  # noqa: BLE001 - no active run
        return lambda _payload: None


IMAGE_DESCRIPTIONS_SECTION_MARKER = "\n\n---\nImage descriptions:\n"


def retrieval_query_without_image_descriptions(message_content: object) -> object:
    """Return the message content with the ``Image descriptions`` section removed.

    ``resolve_human_message_images`` appends the description of every attached
    image to the person's words. The store embeds the retrieval query once per
    search, so the description lengthened every embedding: measured
    2026-10-02 on one thread, ``load_consciousness`` took 715 ms for "What do I
    look like?" and 2,910 ms for the same words followed by a 64-word picture
    description. A picture description also retrieves nothing about who the
    avatar is, so the query keeps only the person's own words. A message that
    is only an image keeps the descriptions, so the query is never empty.
    """
    if not isinstance(message_content, str):
        return message_content
    person_words, marker, _image_descriptions = message_content.partition(
        IMAGE_DESCRIPTIONS_SECTION_MARKER
    )
    if marker and person_words.strip():
        return person_words
    return message_content


async def resolve_human_message_images(
    state: GlobalState, config: RunnableConfig, runtime: Runtime[GlobalContext]
):
    """Replace multimodal HumanMessage (base64 image blocks) with plain text descriptions.

    The rewritten message keeps the original ``id`` and ``additional_kwargs``
    (minus the consumed ``image_filenames``), so an ambient observation stays
    hidden and tagged after the images are gone. An ambient observation is
    described with ``DESCRIBE_AMBIENT_IMAGE_PROMPT`` (what the person is doing,
    what is on the screen) — or, when scene narration is on, with
    ``DESCRIBE_SCENE_FOR_NARRATION_PROMPT``, which describes the scene for
    somebody who cannot see it and is about to hear this read aloud — and each
    section is labelled by source
    (``webcam`` / ``screen``) under an ``[AMBIENT_OBSERVATION ...]`` header
    the triage node reads. Every description's usage is folded into the
    ``image_model_*`` state channels and emitted as an
    ``image_description_usage`` stream event so the API can meter the call.

    A ``microphone`` source is passed through as a placeholder line: audio
    observations ride the same call, and transcribing them here is the seam
    for that follow-up.
    """
    from src.anubis.utils.ambient.observations import (
        ambient_details,
        is_ambient_observation,
        is_narration_observation,
        observation_header,
    )

    msgs = state.get("messages") or []
    if not msgs:
        return {}
    last = msgs[-1]
    if not isinstance(last, HumanMessage):
        return {}

    content = last.content
    if isinstance(content, str) or not isinstance(content, list):
        return {}

    has_image = any(
        _image_url_from_content_block(b) for b in content if isinstance(b, dict)
    )
    if not has_image:
        return {}

    if not last.id:
        logger.warning(
            "resolve_human_message_images: HumanMessage missing id; skipping replacement"
        )
        return {}

    from src.anubis.utils.tools.minecraft.minecraft_body_tools import (
        DESCRIBE_MINECRAFT_VIEW_PROMPT,
        MINECRAFT_VIEW_FILE_NAME,
    )

    additional_kwargs = dict(last.additional_kwargs or {})
    filenames = additional_kwargs.pop("image_filenames", None) or []
    ambient = ambient_details(last) if is_ambient_observation(last) else None
    sources = list((ambient or {}).get("sources") or [])
    if ambient is not None and is_narration_observation(ambient):
        # Scene narration: this description is read aloud, within seconds, to
        # somebody who cannot see the scene. A description written for an
        # avatar deciding whether to speak is the wrong description here — it
        # leads with what is interesting rather than with what is in the way.
        from src.anubis.utils.schema import describe_scene_for_narration_prompt
        from src.anubis.utils.tools.vision.accessibility_tools import (
            NARRATION_PACE_OPTIONS,
            narration_word_budget,
        )

        # How long this reading may run to follows how often readings arrive:
        # eighty words is a twenty-second reading, which at a five-second pace
        # leaves the listener permanently behind the scene.
        pace_seconds = ambient.get("narration_seconds") or NARRATION_PACE_OPTIONS[0]
        descriptor = ImageDescriptionClass(
            system_prompt=describe_scene_for_narration_prompt(
                narration_word_budget(pace_seconds), pace_seconds
            )
        )
    elif ambient is not None:
        from src.anubis.utils.schema import DESCRIBE_AMBIENT_IMAGE_PROMPT

        descriptor = ImageDescriptionClass(system_prompt=DESCRIBE_AMBIENT_IMAGE_PROMPT)
    elif filenames and all(
        str(filename) == MINECRAFT_VIEW_FILE_NAME for filename in filenames
    ):
        # The Minecraft body's own view, attached by the companion to a sight
        # question: a short description of a flat-coloured game view.
        descriptor = ImageDescriptionClass(system_prompt=DESCRIBE_MINECRAFT_VIEW_PROMPT)
    else:
        descriptor = ImageDescriptionClass()
    writer = _stream_writer_or_noop()
    img_index = 0
    text_chunks: list[str] = []
    image_sections: list[str] = []
    usage_calls = 0
    usage_prompt_tokens = 0
    usage_completion_tokens = 0
    usage_total_cost = 0.0
    usage_latencies: list[float] = []
    # One pending cost item per described picture, folded into the next
    # avatar reply's ``turn_cost`` (see ``src/anubis/utils/billing/turn_cost.py``).
    from src.anubis.utils.billing.turn_cost import (
        INFERENCE_TYPE_IMAGE_DESCRIPTION,
        pending_turn_cost_item,
    )

    image_description_cost_items: list[dict] = []

    for block in content:
        if not isinstance(block, dict):
            continue
        url = _image_url_from_content_block(block)
        if url:
            fname = (
                filenames[img_index]
                if img_index < len(filenames)
                else f"image_{img_index + 1}"
            )
            label = (
                sources[img_index]
                if ambient is not None and img_index < len(sources)
                else fname
            )
            img_index += 1
            try:
                meta = await descriptor.describe(url, fname)
                desc = (meta.get("description") or "").strip()
                usage_calls += 1
                usage_prompt_tokens += int(meta.get("input_tokens") or 0)
                usage_completion_tokens += int(meta.get("output_tokens") or 0)
                usage_total_cost += float(meta.get("total_cost") or 0.0)
                usage_latencies.append(float(meta.get("latency_ms") or 0.0))
                writer(
                    {
                        "type": "image_description_usage",
                        "source": label,
                        "input_tokens": int(meta.get("input_tokens") or 0),
                        "output_tokens": int(meta.get("output_tokens") or 0),
                        "total_tokens": int(meta.get("total_tokens") or 0),
                        "total_cost": float(meta.get("total_cost") or 0.0),
                        "latency_ms": float(meta.get("latency_ms") or 0.0),
                        "model_name": meta.get("model_name"),
                    }
                )
                image_description_cost_items.append(
                    pending_turn_cost_item(
                        INFERENCE_TYPE_IMAGE_DESCRIPTION,
                        model_name=meta.get("model_name"),
                        prompt_tokens=int(meta.get("input_tokens") or 0),
                        completion_tokens=int(meta.get("output_tokens") or 0),
                        cost_usd=float(meta.get("total_cost") or 0.0),
                        latency_ms=float(meta.get("latency_ms") or 0.0),
                        observation_id=(ambient or {}).get("observation_id"),
                        source=label,
                    )
                )
            except Exception as exc:
                logger.exception("Image describe failed for %s: %s", fname, exc)
                desc = "[Image could not be described.]"
            if ambient is not None:
                image_sections.append(f"{label}: {desc}")
            else:
                image_sections.append(f"[{fname}]\n{desc}")
            continue
        tx = _text_from_content_block(block)
        if tx:
            text_chunks.append(tx)

    base_text = "\n\n".join(text_chunks).strip()
    out_parts: list[str] = []
    if ambient is not None:
        for source in sources[img_index:]:
            if source == "microphone":
                image_sections.append(
                    "microphone: (audio transcription is not yet enabled for ambient observations)"
                )
        out_parts.append(observation_header(ambient))
        if base_text:
            out_parts.append(base_text)
        out_parts.append("\n\n".join(image_sections))
        final_text = "\n".join(part for part in out_parts if part)
    else:
        if base_text:
            out_parts.append(base_text)
        if image_sections:
            out_parts.append("---\nImage descriptions:\n" + "\n\n".join(image_sections))
        final_text = "\n\n".join(out_parts)

    update: dict = {
        "messages": [
            RemoveMessage(id=last.id),
            HumanMessage(
                id=last.id, content=final_text, additional_kwargs=additional_kwargs
            ),
        ]
    }
    if usage_calls:
        previous_calls = int(state.get("image_model_calls_count") or 0)
        previous_latencies = list(state.get("image_model_response_latency_list_ms") or [])
        all_latencies = previous_latencies + usage_latencies
        update.update(
            {
                "image_model_calls_count": previous_calls + usage_calls,
                "image_model_prompt_tokens": int(state.get("image_model_prompt_tokens") or 0)
                + usage_prompt_tokens,
                "image_model_completion_tokens": int(
                    state.get("image_model_completion_tokens") or 0
                )
                + usage_completion_tokens,
                "image_model_total_tokens": int(state.get("image_model_total_tokens") or 0)
                + usage_prompt_tokens
                + usage_completion_tokens,
                "image_model_total_cost": float(state.get("image_model_total_cost") or 0.0)
                + usage_total_cost,
                "image_model_response_latency_list_ms": usage_latencies,
                "image_model_average_latency_ms": (
                    sum(all_latencies) / len(all_latencies) if all_latencies else 0.0
                ),
            }
        )
    if image_description_cost_items:
        update["pending_turn_cost_items"] = [
            *(state.get("pending_turn_cost_items") or []),
            *image_description_cost_items,
        ]
    return update


def _flag_enabled(value: object, default: bool = True) -> bool:
    if value is None:
        return default
    return str(value).strip().upper() == "TRUE"


# Summary updates for one conversation are serialized in-process, so two turns
# sent in quick succession do not both read the same previous summary and have
# the slower of the two overwrite the faster one's result. Keyed by thread id,
# each entry holds the lock and the number of updates using the lock; the entry
# is dropped when the last update for that thread finishes.
_conversation_sentiment_summary_locks: dict[str, tuple[asyncio.Lock, int]] = {}


async def _update_conversation_sentiment_one_at_a_time(
    store, user_id: str, assistant_id: str, thread_id: str, messages: list
):
    """Refresh the running conversation sentiment summary, one update per thread at a time."""
    summary_lock, update_count = _conversation_sentiment_summary_locks.get(
        thread_id, (asyncio.Lock(), 0)
    )
    _conversation_sentiment_summary_locks[thread_id] = (summary_lock, update_count + 1)
    try:
        async with summary_lock:
            return await update_current_conversation_sentiment(
                store, user_id, assistant_id, thread_id, messages
            )
    finally:
        summary_lock, update_count = _conversation_sentiment_summary_locks[thread_id]
        if update_count <= 1:
            del _conversation_sentiment_summary_locks[thread_id]
        else:
            _conversation_sentiment_summary_locks[thread_id] = (
                summary_lock,
                update_count - 1,
            )


async def _observe_user_in_background(
    *,
    store,
    context: GlobalContext,
    user_id: str | None,
    assistant_id: str | None,
    thread_id: str | None,
    creator_id: str | None,
    messages: list,
    latest_text: str,
    immediate_sentiment_task: "asyncio.Task",
) -> None:
    """Record every slow observation signal after ``observe_user`` has returned.

    Runs detached from the turn (``schedule_detached``), so the avatar's reply
    never waits for a store write or for the conversation sentiment summary's
    model call. The results reach the system prompt through the store on the
    next turn: ``load_consciousness`` reads the stored running summary and the
    stored emotional state. Best effort throughout — every failure is logged
    and dropped, exactly as when the signals were gathered inline.
    """

    async def _no_signal():
        return None

    engagement_coroutine = None
    sentiment_summary_coroutine = None
    pending_coroutine = None
    if store is not None and user_id and assistant_id:
        engagement_coroutine = record_engagement(store, user_id, assistant_id, thread_id)
        if thread_id and _flag_enabled(
            getattr(context, "conversation_sentiment_per_turn_enabled", "TRUE")
        ):
            sentiment_summary_coroutine = _update_conversation_sentiment_one_at_a_time(
                store, user_id, assistant_id, thread_id, messages
            )
        if thread_id:
            pending_coroutine = mark_thread_pending(
                store,
                user_id=user_id,
                assistant_id=assistant_id,
                thread_id=thread_id,
                creator_id=creator_id,
            )

    engagement_signal, conversation_sentiment_signal, pending_signal = (
        await asyncio.gather(
            engagement_coroutine or _no_signal(),
            sentiment_summary_coroutine or _no_signal(),
            pending_coroutine or _no_signal(),
            return_exceptions=True,
        )
    )
    for signal_name, signal in (
        ("engagement", engagement_signal),
        ("conversation sentiment", conversation_sentiment_signal),
        ("pending marker", pending_signal),
    ):
        if isinstance(signal, Exception):
            logger.warning("observe_user: %s failed: %s", signal_name, signal)

    # The avatar's own emotional state is moved by this turn. The state reuses
    # the Go Emotions reading ``observe_user`` started (the same task, so the
    # message is classified once) and adds no model call. An avatar with no
    # emotional baseline yet simply has no state to move.
    if not (
        store is not None
        and creator_id
        and assistant_id
        and _flag_enabled(getattr(context, "current_emotion_enabled", "TRUE"))
    ):
        return
    try:
        immediate_sentiment = await immediate_sentiment_task
    except Exception as sentiment_error:  # noqa: BLE001 - best effort
        logger.warning("observe_user: immediate sentiment failed: %s", sentiment_error)
        immediate_sentiment = None
    try:
        await refresh_current_emotion(
            store,
            creator_id,
            assistant_id,
            incoming_message_text=latest_text,
            incoming_message_base_emotion=(
                immediate_sentiment.get("base_emotion")
                if isinstance(immediate_sentiment, dict)
                else None
            ),
            half_life_hours=float(
                getattr(context, "current_emotion_decay_hours", 6.0) or 6.0
            ),
        )
    except Exception as emotion_error:  # noqa: BLE001 - never cost the user a reply
        logger.warning("observe_user: emotional state failed: %s", emotion_error)


# The badge entries of the name changes the latest system-prompt build applied,
# and the state value the ``load_consciousness`` node writes for the entries.
_name_fact_entries_of_latest_build: contextvars.ContextVar[list[dict[str, str]] | None] = (
    contextvars.ContextVar("name_fact_entries_of_latest_build", default=None)
)
_name_facts_state_value_of_latest_build: contextvars.ContextVar[dict | None] = (
    contextvars.ContextVar("name_facts_state_value_of_latest_build", default=None)
)


def _announce_name_facts_once(state: object, latest_message: object) -> None:
    """Announce the name changes of the latest build once per human message.

    The avatar's loop rebuilds the system prompt after every tool call with the
    same human message; the stored message id keeps the second build silent.
    """
    entries = _name_fact_entries_of_latest_build.get()
    _name_fact_entries_of_latest_build.set(None)
    _name_facts_state_value_of_latest_build.set(None)
    if not entries:
        return
    message_id = getattr(latest_message, "id", None)
    earlier = (state.get("name_facts_learned_in_turn") if isinstance(state, dict) else None) or {}
    if message_id and earlier.get("message_id") == message_id:
        return
    from src.anubis.utils.learning.fact_learned import announce_fact_learned

    for entry in entries:
        announce_fact_learned(
            entry["fact"],
            kind=entry.get("kind", "preference"),
            status=entry.get("status", "learned"),
            previous_fact=entry.get("previous_fact"),
        )
    if message_id:
        _name_facts_state_value_of_latest_build.set(
            {"message_id": message_id, "facts": entries}
        )


async def _apply_names_stated_in_latest_message(
    store: object, user_id: str | None, assistant_id: str | None, latest_message: object
) -> tuple[list[str], str | None]:
    """Apply every name the user states or rejects in the latest message.

    Returns the rejected names and the newly stated name. Only the user's own
    typed or spoken words count: a hidden ambient observation and a spoken turn
    in which another person spoke are skipped, because a name stated by another
    voice in the room is not the user's name. A failure never fails the turn.
    """
    try:
        if not isinstance(latest_message, HumanMessage) or not user_id or not assistant_id:
            return [], None
        additional_kwargs = getattr(latest_message, "additional_kwargs", None) or {}
        if additional_kwargs.get("hidden") or additional_kwargs.get("kind") == "ambient_observation":
            return [], None
        if (additional_kwargs.get("speakers") or {}).get("others_spoke"):
            return [], None
        from src.anubis.utils.learning.address_correction import (
            apply_names_stated_in_message_with_reports,
            extract_rejected_address_names,
            extract_stated_user_name,
            learned_fact_entries_for_name_reports,
        )

        latest_text = message_text(latest_message.content)
        if not extract_rejected_address_names(latest_text) and not extract_stated_user_name(
            latest_text
        ):
            return [], None
        rejected_names, stated_name, reports = await apply_names_stated_in_message_with_reports(
            store, user_id, assistant_id, latest_text
        )
        _name_fact_entries_of_latest_build.set(
            learned_fact_entries_for_name_reports(rejected_names, stated_name, reports)
        )
        return rejected_names, stated_name
    except Exception as name_error:  # noqa: BLE001 - a name update must never fail a turn
        logger.warning("Applying the names stated in the latest message failed: %s", name_error)
        return [], None


async def observe_user(
    state: GlobalState, config: RunnableConfig, runtime: Runtime[GlobalContext]
):
    """Read the user's latest message and record engagement, sentiment, and pending learning.

    Runs in the outer workflow in parallel with ``resolve_human_message_images``
    and the moderation branch, and the join waits for every branch before the
    avatar runs — so anything this node awaits is time the person spends
    waiting for the first word of the reply. The node therefore awaits only
    one thing, and only briefly: the Go Emotions reading of the latest message,
    bounded by ``OBSERVE_USER_INLINE_EMOTION_BUDGET_MILLISECONDS``. Every other
    signal (engagement counters, the pending-sweep marker, the running
    conversation sentiment summary — a model call — and the avatar's emotional
    state) is recorded by ``_observe_user_in_background`` on a detached task.

    Writes:
      - ``current_user_emotions``: the immediate Go Emotions reading, rendered,
        or an empty string when the reading missed the budget (so the prompt
        never shows the previous message's reading as this message's).
    Side effects on the store, after the node has returned: the engagement
    record, the running conversation sentiment record, the pending-sweep
    marker, and the avatar's current emotional state. ``load_consciousness``
    reads the stored summary, so the prompt carries the newest summary that
    has finished — at most one turn old. A process restart can lose an
    in-flight update; the learning sweep re-runs the summary once the account
    goes idle.

    Hidden ambient observations (webcam or screen snapshots the conversation
    partner never typed) are not the person's own words and are skipped.
    """
    messages = state.get("messages") or []
    if not messages or not isinstance(messages[-1], HumanMessage):
        return {}
    if (config or {}).get("configurable", {}).get("skip_observation"):
        return {}
    try:
        from src.anubis.utils.ambient.observations import is_ambient_observation

        if is_ambient_observation(messages[-1]):
            return {}
    except Exception:  # noqa: BLE001 - the observation check must never fail a turn
        pass
    latest_text = message_text(messages[-1].content).strip()
    if not latest_text:
        return {}

    from src.anubis.utils.background_tasks import schedule_detached

    context = _global_context_from_runtime(runtime)
    user_id = (state.get("user_state") or {}).get("user_id")
    assistant_id = (state.get("assistant_state") or {}).get("assistant_id")
    configurable = config.get("configurable", {}) if config else {}
    thread_id = configurable.get("thread_id")
    creator_id = (
        (configurable.get("assistant_ctx") or {}).get("metadata") or {}
    ).get("user_id")
    store = getattr(runtime, "store", None)

    # One classification task serves both the inline reading and the detached
    # emotional-state update, so the message is classified exactly once.
    immediate_sentiment_task = asyncio.ensure_future(
        classify_user_message_sentiment(latest_text)
    )
    schedule_detached(
        _observe_user_in_background(
            store=store,
            context=context,
            user_id=user_id,
            assistant_id=assistant_id,
            thread_id=thread_id,
            creator_id=creator_id,
            messages=list(messages),
            latest_text=latest_text,
            immediate_sentiment_task=immediate_sentiment_task,
        ),
        task_name=f"observe_user:{thread_id}",
    )

    inline_budget_seconds = (
        max(
            0.0,
            float(
                getattr(context, "observe_user_inline_emotion_budget_milliseconds", 150)
                or 0
            ),
        )
        / 1000.0
    )
    immediate_sentiment = None
    try:
        # ``shield`` keeps the classification running for the detached task
        # when the inline wait gives up.
        immediate_sentiment = await asyncio.wait_for(
            asyncio.shield(immediate_sentiment_task), timeout=inline_budget_seconds
        )
    except asyncio.TimeoutError:
        logger.info(
            "observe_user: Go Emotions reading missed the %.0f ms budget; "
            "the prompt omits the reading this turn",
            inline_budget_seconds * 1000,
        )
    except Exception as sentiment_error:  # noqa: BLE001 - never cost the user a reply
        logger.warning("observe_user: immediate sentiment failed: %s", sentiment_error)

    return {
        "current_user_emotions": (
            render_immediate_sentiment(immediate_sentiment)
            if isinstance(immediate_sentiment, dict)
            else ""
        )
    }


async def join_user_observation(state: GlobalState):
    """Join point after the parallel image-resolution and user-observation branches.

    Both branches must finish before the turn is routed (ambient triage or the
    avatar); the node itself changes nothing.
    """
    return {}


async def _build_consciousness_system_message_update(
    state, config: RunnableConfig, runtime: Runtime[GlobalContext]
) -> dict:
    """Pure helper that rebuilds the avatar's system prompt + identity doc snapshots.

    Returns a dict with the same shape the ``load_consciousness`` node has always
    produced (``system_message`` pinned to a fixed UUID, ``user_identity_documents``,
    ``assistant_identity_documents``). The pinned ID lets ``add_messages`` replace
    rather than append, which is what gives the deep agent middleware a single
    "latest prompt" slot to read from on every LLM call.

    Accepts a generic ``state`` mapping so it can be called from both the outer
    LangGraph node (operates on ``GlobalState``) and the in-agent
    ``load_consciousness`` tool (operates on ``AvatarDeepAgentState``); both
    schemas expose the same keys this helper reads.


    # TODO: REDUCE FP; There are hundreds of non-salient documents being retrieved

    """
    _RETRIEVAL_LIMIT = 10
    _FILTER_SCORE = 0.5

    user_id = state["user_state"]["user_id"]
    assistant_id = state["assistant_state"]["assistant_id"]
    user_is_creator = state.get('user_is_creator', False)

    # Update Name and Description of User and Assistant if provided in the context
    logger.info("conscioussness breakpoint")
    if getattr(runtime, "context"):
        if isinstance(runtime.context.assistant_ctx, AssistantContext):
            assistant_name = getattr(runtime.context.assistant_ctx, "name", None)
            assistant_description = getattr(
                runtime.context.assistant_ctx, "description", None
            )
        else:
            assert type(runtime.context.assistant_ctx) is dict
            assistant_name = runtime.context.assistant_ctx.get("name", None)
            assistant_description = runtime.context.assistant_ctx.get(
                "description", None
            )

        if isinstance(runtime.context.user_ctx, UserContext):
            user_name = getattr(runtime.context.user_ctx, "name", None)
            user_description = getattr(runtime.context.user_ctx, "description", None)
        else:
            assert type(runtime.context.user_ctx) is dict
            user_name = runtime.context.user_ctx.get("name", None)
            user_description = runtime.context.user_ctx.get("description", None)
    else:
        assert type(config.get("assistant_ctx", {}) is dict)
        assistant_name = (
            config.get("configurable", {}).get("assistant_ctx", {}).get("name", None)
        )
        assistant_description = (
            config.get("configurable", {})
            .get("assistant_ctx", {})
            .get("description", None)
        )

        assert type(config.get("user_ctx", {}) is dict)
        user_name = config.get("user_ctx", {}).get("name", None)
        user_description = config.get("user_ctx", {}).get("description", None)

    # The API hands every run the one shared ``app.state.context``, whose
    # ``assistant_ctx`` and ``user_ctx`` are empty defaults. The avatar row's
    # real name and description ride in ``config["configurable"]`` instead, so
    # reading only ``runtime.context`` always missed the avatar's name and fell
    # through to the vector-search fallback below. Fill every missing identity
    # field from ``config["configurable"]`` before falling back.
    configurable_assistant_context = (
        config.get("configurable", {}).get("assistant_ctx") or {}
    )
    configurable_user_context = config.get("configurable", {}).get("user_ctx") or {}
    if isinstance(configurable_assistant_context, dict):
        if assistant_name is None:
            assistant_name = configurable_assistant_context.get("name")
        if assistant_description is None:
            assistant_description = configurable_assistant_context.get("description")
    if isinstance(configurable_user_context, dict):
        if user_name is None:
            user_name = configurable_user_context.get("name")
        if user_description is None:
            user_description = configurable_user_context.get("description")

    # A blank name is as absent as ``None``. The fallback name lookups below
    # are gated on ``is None``, so an avatar row carrying an empty-string name
    # skipped the lookup entirely and rendered ``=== YOUR NAME ===`` empty —
    # leaving the avatar with no anchor by which to notice that an identity
    # fact naming it in the third person contradicts who it is. Normalising
    # blank to ``None`` here makes both gates agree on what "missing" means.
    if isinstance(assistant_name, str) and not assistant_name.strip():
        assistant_name = None
    if isinstance(user_name, str) and not user_name.strip():
        user_name = None

    if assistant_description is not None:
        state["assistant_state"].update(
            {"assistant_description": assistant_description}
        )

    if user_description is not None:
        state["user_state"].update({"user_description": user_description})

    # The identity namespaces are contractually loaded in full every turn (see the
    # READ ME in identity_tools.py). ``asearch`` defaults to limit=10 and, with no
    # query, returns an arbitrary slice — which silently dropped media-ingested
    # identity facts (e.g. an uploaded résumé's education history) from the prompt,
    # producing recall false-negatives. Pass the latest user message as the
    # relevance query and raise the limit to 1000 so every identity document is
    # surfaced (relevance-ranked only if the count ever exceeds the limit).

    """

    QUERY CREATION FOR SALIENT DOCUMENT RETRIEVAL

    """
    # embedding model microsoft/harrier-oss-v1-270m uses instructions in the query for retrieval as trained

    last_message_content = state["messages"][-1].content
    last_message_text = message_text(last_message_content)
    # A composer-chip harvest is machine traffic about JSON lists. Searching
    # identity with that wording ranks documents about suggestions instead of
    # who the avatar is — opening chips then come back as generic check-ins.
    if is_conversation_suggestion_harvest_text(last_message_text):
        query = identity_retrieval_query_for_suggestion_harvest(
            assistant_name=assistant_name,
            assistant_description=assistant_description,
        )
    else:
        query = retrieval_query_without_image_descriptions(last_message_content)
        if isinstance(query, list):
            _TASK_DESCRIPTION = "Given the query, retrieve information that is salient to the conversation and semantically similar to the query text."
            query = f"Instruct: {_TASK_DESCRIPTION}\nQuery: {query[0]['text']}"

    creator_id = config["configurable"]["assistant_ctx"]["metadata"]["user_id"]

    # A name change in the latest message ("do not call me David", "my name is
    # Sam") is applied to the store BEFORE the lookups below, so the prompt built
    # for this very turn already carries the current name and no rejected name.
    # The check is a regular expression over the user's own words (no model
    # call), and the store is touched only when the latest message states or
    # rejects a name.
    # The pre-request token estimate builds the prompt from a synthetic state and
    # must not write the store: a name applied by the estimate would be reported
    # as already known by the turn that follows.
    if not state.get("skip_name_learning"):
        await _apply_names_stated_in_latest_message(
            runtime.store, user_id, assistant_id, state["messages"][-1]
        )
    # The learned-fact badge: a name change is announced on the stream here and
    # handed to ``think`` through the ``load_consciousness`` node's state update.
    _announce_name_facts_once(state, state["messages"][-1])

    user_identity_namespace = (assistant_id, user_id, "identity")
    assistant_identity_namespace = (creator_id, assistant_id, "identity")
    assistant_identity_memory_namespace = (
        creator_id,
        assistant_id,
        "identity_memory",
    )
    assistent_reference_image_identity_namespace = (
        creator_id,
        assistant_id,
        "reference_image",
    )
    assistant_memory_namespace = (user_id, assistant_id, "memory")
    # Owner-scoped, NOT conversing-user-scoped: calibrate_ground_truth writes the
    # style profile under (creator_id, assistant_id, "style_profile") and
    # invalidates that same cache key. Building this from ``user_id`` meant the
    # cached entry could never be the one the writer invalidates, and could never
    # hold a hit for anyone but the owner.
    style_profile_namespace = (creator_id, assistant_id, "style_profile")
    # Continuous learning: every learning section is fetched in one batch keyed
    # on the conversing user, the avatar, and (for the running sentiment) the
    # conversation thread. ``config`` carries no thread on the estimation path,
    # in which case the current-conversation section is simply empty.
    learning_thread_id = config.get("configurable", {}).get("thread_id")
    learning_context = _global_context_from_runtime(runtime)
    psychological_profile_max_characters = int(
        getattr(learning_context, "psychological_profile_max_characters", 6000) or 6000
    )
    learning_retrieval_limit = int(
        getattr(learning_context, "learning_prompt_retrieval_limit", 10) or 10
    )

    """

    CONCURRENT VECTORSTORE RETRIEVAL

    Every store lookup below depends only on the identifiers and the query
    computed above — no lookup depends on another lookup's result — so all the
    lookups are dispatched together through ``asyncio.gather`` and the total
    store latency collapses from the sum of every round-trip to the single
    slowest round-trip.

    """

    async def _skip_fallback_name_search() -> list:
        """Stand-in coroutine for when a fallback name search is unnecessary.

        Returning an empty list keeps the ``asyncio.gather`` result tuple
        positional when the name already arrived via the runtime context.
        """
        return []

    """ POSSIBLE IMPROVEMENT: CREATE A `NAME` NAMESPACE FOR STORAGE AND RETRIEVAL EXPLICITLY: """
    _TASK_DESCRIPTION_NAME_LOOKUP = (
        "Given the query, FIND THE ANSWER TO THE QUESTION WHAT IS YOUR NAME?"
    )

    (
        assistant_possible_name,
        user_possible_name,
        user_identity_document_items,
        assistant_identity_document_items,
        retrieved_identity_memories_items,
        reference_image_items,
        retrieved_memories_items,
        direct_quote_items,
        retrieved_knowledge_items,
        analyzed_trait_items,
        style_profile_ITEM,
        learning_sections,
        psychological_profile_text,
        current_assistant_emotion_text,
    ) = await asyncio.gather(
        # Fallback name searches only run when the context did not provide a name
        (
            runtime.store.asearch(
                assistant_identity_namespace,
                query=f"Instruct: {_TASK_DESCRIPTION_NAME_LOOKUP}\nQuery: {'WHAT IS YOUR NAME?'}",
                limit=_RETRIEVAL_LIMIT,
            )
            if assistant_name is None
            else _skip_fallback_name_search()
        ),
        (
            runtime.store.asearch(
                (assistant_id, user_id, "identity"),
                query=f"Instruct: {_TASK_DESCRIPTION_NAME_LOOKUP}\nQuery: {'WHAT IS YOUR NAME?'}",
                limit=_RETRIEVAL_LIMIT,
            )
            if user_name is None
            else _skip_fallback_name_search()
        ),
        runtime.store.asearch(
            user_identity_namespace, query=query, limit=_RETRIEVAL_LIMIT
        ),
        runtime.store.asearch(
            assistant_identity_namespace, query=query, limit=_RETRIEVAL_LIMIT
        ),
        runtime.store.asearch(
            assistant_identity_memory_namespace, query=query, limit=_RETRIEVAL_LIMIT
        ),
        # Cached: the reference image only changes on upload or deletion; the
        # write and delete sites invalidate the cache entry (see store_cache.py).
        aget_through_cache(
            runtime.store, assistent_reference_image_identity_namespace, assistant_id
        ),
        runtime.store.asearch(
            assistant_memory_namespace, query=query, limit=_RETRIEVAL_LIMIT
        ),
        runtime.store.asearch(
            (creator_id, assistant_id, "quote"), query=query, limit=_RETRIEVAL_LIMIT
        ),
        runtime.store.asearch(
            (creator_id, assistant_id, "document"),
            query=query,
            limit=_RETRIEVAL_LIMIT,
        ),
        runtime.store.asearch(
            (creator_id, assistant_id, "analysis"), query=query, limit=_RETRIEVAL_LIMIT
        ),
        # Cached: the style profile only changes on stylometric recalibration;
        # the write and delete sites invalidate the cache entry (see store_cache.py).
        aget_through_cache(runtime.store, style_profile_namespace, "style_profile"),
        retrieve_learning_sections(
            runtime.store,
            user_id,
            assistant_id,
            thread_id=learning_thread_id,
            query=query if isinstance(query, str) else str(query),
            limit=learning_retrieval_limit,
        ),
        # The consolidated psychological profile and the avatar's live emotional
        # state. Both are single-key records read through the store cache, added
        # to the gather that was already running rather than to a new round trip,
        # so neither costs the turn measurable time. They are deliberately NOT
        # retrieved by similarity: how a person gives affection or reacts under
        # strain bears on every reply, not only on replies whose topic happens to
        # resemble the finding.
        read_profile_text(
            runtime.store,
            creator_id,
            assistant_id,
            max_characters=psychological_profile_max_characters,
        ),
        read_current_emotion_text(runtime.store, creator_id, assistant_id),
    )

    # Both names are read back out of ``state`` further down, where the prompt is
    # assembled — so a name recovered by the fallback lookup has to be written
    # into ``state`` here as well. Assigning only the local variable left the
    # recovered name behind and rendered the prompt section empty.
    # The fallback name search always returns the nearest identity fact, even
    # when no identity fact holds a name. Taking the nearest fact without a
    # score floor rendered "I do not swear or curse." as the avatar's name.
    # The assistant name search uses the same score floor as the user name
    # search, so an avatar without a stored name gets an empty name section.
    if assistant_name is None:
        if len(assistant_possible_name) > 0 and (
            getattr(assistant_possible_name[0], "score", 0) > _FILTER_SCORE
        ):
            assistant_name = (
                getattr(assistant_possible_name[0], "value")
                .get("document", {})
                .get("kwargs", {})
                .get("metadata", {})
                .get("fact", "")
            )
        else:
            assistant_name = ""
    state["assistant_state"].update({"assistant_name": assistant_name})

    if user_name is None:
        if len(user_possible_name) > 0 and (
            getattr(user_possible_name[0], "score", 0) > _FILTER_SCORE
        ):
            user_name = (
                getattr(user_possible_name[0], "value")
                .get("document", {})
                .get("kwargs", {})
                .get("metadata", {})
                .get("fact", "")
            )
        else:
            user_name = ""
    state["user_state"].update({"user_name": user_name})

    """ 
    
    Load User Identity documents (always from store — checkpoint cache is not authoritative). 
    
    INFORMATION ABOUT THE USER SALIENT TO THE CONVERSATION
    
    """

    # Filter the retrieved documents to a salience threshold
    user_identity_document_items = [
        item
        for item in user_identity_document_items
        if item.score and item.score > _FILTER_SCORE
    ]

    # STATEFUL: merge the docs persisted in graph state with this turn's retrieval,
    # de-duplicated by stable id (the fresh store copy wins, so edits are reflected).
    # Identity channels are never salience-pruned — the avatar must not forget identity.
    # Facts about the user are mutable: a fact the user replaced or rejected is
    # deleted from the store, in this conversation or in another conversation.
    # Thread state would otherwise carry the deleted fact forever, so the prior
    # documents are first reconciled with the store by document id.
    from src.anubis.utils.learning.user_fact_relearning import (
        reconcile_documents_with_store,
    )

    prior_user_identity_documents = await reconcile_documents_with_store(
        runtime.store, user_identity_namespace, state.get("user_identity_documents")
    )
    user_identity = await merge_dedup_threshold_documents(
        prior_user_identity_documents,
        user_identity_document_items,
        query,
        apply_threshold=False,
    )

    """ 
    
    Load Assistant Identity documents 
    
    ASSISTANT IDENTITY DOCUMENTS ARE INFORMATION FROM A PRIMARY SOURCE (USES THE QUERY FOR CONVERSATION SALIENCE)
    
    """

    # Filter the retrieved documents to a salience threshold

    # IDENTITY RELATED FACTS ARE NOT FILTERED TO PERSIST FACTS OF THE AVATAR'S IDENTITY.
    # assistant_identity_document_items = [item for item in assistant_identity_document_items if item.score and item.score > _FILTER_SCORE]

    # STATEFUL: merge the persisted assistant identity docs with this turn's retrieval
    # (fresh store copy wins on id collision so in-place edits show new content; docs
    # deleted from the store were pruned from state by the edit/delete tools). Never
    # salience-pruned — the avatar must not forget its own identity.
    assistant_identity = await merge_dedup_threshold_documents(
        state.get("assistant_identity_documents"),
        assistant_identity_document_items,
        query,
        apply_threshold=False,
    )

    """ 

    LEARNED INFORMATION ABOUT THE IDENTITY OF THE AVATAR THROUGH NATURAL LANGUAGE FROM THE USER-CREATOR
    
    PERSISTENT INFORMATION ABOUT THE AVATAR'S IDENTITY

    """

    # Filter the retrieved identity_memories to a salience threshold

    # IDENTITY RELATED FACTS ARE NOT FILTERED TO PERSIST FACTS OF THE AVATAR'S IDENTITY.
    # retrieved_identity_memories_items = [item for item in retrieved_identity_memories_items if item.score and item.score > _FILTER_SCORE]

    # Merged into the same persisted channel: prior state already holds identity_memory
    # docs, so union via the dedup helper instead of a blind extend (fresh copy wins).
    assistant_identity = await merge_dedup_threshold_documents(
        assistant_identity,
        retrieved_identity_memories_items,
        query,
        apply_threshold=False,
    )

    """ 
    
    Always merge assistant reference image (creator namespace), including when identity docs are cached 
    
    DESCRIPTIVE REFERENCE IMAGES ARE PERSISTENT INFORMATION ABOUT THE AVATAR'S IDENTITY

    THE REFERENCE IMAGE LOOKUP IS CACHED (store_cache.py) AND ONLY RE-FETCHED WHEN
    THE REFERENCE IMAGE HAS BEEN UPLOADED OR DELETED SINCE THE CACHED READ.

    """

    reference_image_items_list: list = []
    if reference_image_items is not None:
        if isinstance(reference_image_items, (list, tuple)):
            reference_image_items_list = list(reference_image_items)
        else:
            reference_image_items_list = [reference_image_items]

    reference_image_doc = reduce_docs([], reference_image_items_list)
    assistant_identity = [
        d
        for d in assistant_identity
        if not (getattr(d, "metadata", None) or {}).get("reference_image")
    ]
    assistant_identity.extend(reference_image_doc)

    logger.info("breakpoint")

    """ 
    
    Retrieve memories 
    
    THESE ARE LEARNED MEMORIES SALIENT TO THE CONVERSATION (USES QUERY FOR SEARCH)
    
    """

    # STATEFUL + SALIENCE-PRUNED: episodic memory is the one channel that is
    # re-scored against the current query each turn. Persisted state memories are
    # merged with the fresh retrieval, de-duplicated (fresh copy wins), and every
    # surviving doc must clear the salience threshold — freshly retrieved items
    # reuse their store score, prior-state docs are re-embedded against the query —
    # so stale low-salience memories fall out of state instead of accumulating.
    retrieved_memories = await merge_dedup_threshold_documents(
        state.get("recalled_memory_documents"),
        retrieved_memories_items,
        query,
        apply_threshold=True,
        threshold=_FILTER_SCORE,
    )

    """ 
    
    Retrieve Direct Quotes 
    
    THIS IS WHAT THE AVATAR HAS SAID PRECISELY IN THE PAST (USES QUERY FOR CONVERSATION SALIENCE)
    
    """

    # Few Shot Example of Quotes and Writing style directly from the real-world assistant
    # The QUOTE namespace holds direct quotes from the real-world assistant

    # Filter the direct quotes to a salience threshold
    direct_quote_items = [
        item for item in direct_quote_items if item.score and item.score > _FILTER_SCORE
    ]

    logger.info(f"direct_quote_items: {direct_quote_items}")
    direct_quotes = reduce_docs([], direct_quote_items)

    """ 
    
    Retrieve Documents 
    
    RETRIEVED REFERENCE MATERIAL MUST BE SALIENT TO THE CONVERSATION (USES QUERY FOR THE RETRIEVAL)
    
    """
    # document namespace is reserved for non-quotes that the assistant has access to (bible, menu, reference documentation, etc.)
    logger.info(f"retrieved_knowledge_items: {retrieved_knowledge_items}")
    retrieved_knowledge_items = [
        item
        for item in retrieved_knowledge_items
        if item.score and item.score > _FILTER_SCORE
    ]
    retrieved_knowledge = reduce_docs([], retrieved_knowledge_items)

    """ 
    
    Retrieve Analyzed Latent Traits 
    
    ANALYZED TRAITS MUST BE SALIENT TO THE CONVERSATION (USES QUERY IN RETRIEVAL)
    
    """

    # The analysis namespace holds psycho-analysis findings about the target
    # (beliefs, emotional triggers, relationships, OCEAN, etc.) produced by the
    # process_media_graph analysis stage. Retrieve those relevant to the current
    # conversation by similarity to the user's message.
    logger.info(f"analyzed_trait_items: {analyzed_trait_items}")
    analyzed_traits = reduce_docs([], analyzed_trait_items)

    """ Retrieve Style Profile """
    # Already fetched once, owner-scoped and through the cache, in the concurrent
    # gather above. This used to re-read the same key with an uncached ``aget``,
    # which cost an extra store round-trip on every single turn and left the
    # gather's copy — keyed on the conversing user — permanently unused, seeding
    # the 64-entry LRU with a None entry per distinct visitor to the avatar.
    # style_profile_str will be "" if the style profile does not exist
    style_profile_str = getattr(style_profile_ITEM, "value", {}).get("value", "")

    """ Retrieve Signature Key Phrases """
    # The avatar's auto-discovered signature phrases (built by calibrate_ground_truth
    # from the direct quotes). Stored owner-scoped at
    # (creator_id, assistant_id, "key_phrase_profile") as a JSON list, ordered
    # most distinctive first; rendered here into the LLM-legible block injected
    # as the <SIGNATURE PHRASES> section. Empty string when none have been
    # discovered yet.
    key_phrase_profile_ITEM = await runtime.store.aget(
        (creator_id, assistant_id, "key_phrase_profile"), "key_phrase_profile"
    )
    key_phrase_list_str = getattr(key_phrase_profile_ITEM, "value", {}).get("value", "")
    # The loader accepts every shape this key has ever held (a bare list, a
    # detail envelope, or a JSON string of either) and applies the shape guard
    # that keeps markup debris from phrase sets stored before discovery cleaned
    # its corpus ("https t co ...") out of the prompt.
    from src.anubis.utils.dataset.key_phrases import (
        load_key_phrase_profile_phrase_list,
    )

    key_phrase_list = load_key_phrase_profile_phrase_list(key_phrase_list_str)
    # Cap what reaches the prompt. Discovery caps the STORED set too, but a set
    # written before that cap existed can hold hundreds of phrases — roughly
    # forty per upload under the old accumulate-forever scheme — and every one of
    # them was being rendered on every single turn. Because the list is stored
    # most-distinctive-first, the prefix is the best of it.
    prompt_phrase_limit = max(
        1,
        int(
            getattr(learning_context, "key_phrase_prompt_maximum_phrases", 25) or 25
        ),
    )
    key_phrases_str = "\n".join(
        f'- "{phrase}"' for phrase in key_phrase_list[:prompt_phrase_limit]
    )

    prompt_builder = DynamicPromptBuilder()

    # Localize the injected clock to the querying user's timezone (sent by the
    # client as an IANA name in config["configurable"]["user_timezone"]); UTC if absent.
    user_timezone = config.get("configurable", {}).get("user_timezone")
    system_time = datetime.now(tz=_resolve_user_timezone(user_timezone)).isoformat()

    # assistant_identity = state['assistant_state'].get('assistant_identity', [])
    assistant_name = state["assistant_state"].get("assistant_name", "")

    # user_identity = state['user_state'].get('user_identity', [])
    user_name = state["user_state"].get("user_name", "")

    # The real-world place this avatar is pinned to, when the creator pinned the
    # avatar to one. The pin rides the avatar's LangGraph metadata, which the
    # request already carries in ``assistant_ctx``; ``at_place`` on the message
    # request says whether the person is standing at the place right now, so the
    # avatar can greet a visitor who has walked up to the place instead of
    # speaking about the place from a distance. Reading both out of ``config``
    # rather than off ``runtime`` keeps the token-estimation path working.
    assistant_place_section = render_avatar_place_section(
        geo_location_of(
            {
                "metadata": config.get("configurable", {})
                .get("assistant_ctx", {})
                .get("metadata", {})
            }
        ),
        visitor_present=bool(
            config.get("configurable", {}).get("visitor_present_at_place")
        ),
    )

    """ Create System Prompt """

    # How the avatar's own person moves, measured (src/anubis/utils/motion/):
    # one primary-key read, empty until enough footage or camera time exists.
    from src.anubis.utils.motion.prompt_section import read_how_you_move_section

    how_you_move_section = await read_how_you_move_section(assistant_id, runtime.context)

    # How the avatar's own person carries a conversation, counted from real
    # turns (src/anubis/utils/evaluation/conversation_behaviour_profile.py):
    # one cached key read, empty until a profile has been stored for the avatar
    # and CONVERSATION_BEHAVIOUR_PROFILE_ENABLED is TRUE.
    from src.anubis.utils.evaluation.conversation_behaviour_profile import (
        read_conversation_behaviour_section,
    )

    conversation_behaviour_section = await read_conversation_behaviour_section(
        runtime.store, creator_id, assistant_id, runtime.context
    )

    # Elf travel: the one avatar named by ELF_TRAVEL_ASSISTANT_ID reads where
    # the Elf avatar stands today and the hints of the guessing game, built
    # from the travel state without a model call. The section replaces the
    # ordinary place section, which would otherwise tell the Elf avatar only
    # the pin. Every other avatar gets an empty string after one comparison of
    # identifiers.
    from src.anubis.utils.elf_travel.service import read_elf_location_section

    elf_location_section = await read_elf_location_section(
        runtime.store,
        runtime.context,
        creator_id=creator_id,
        assistant_id=assistant_id,
        visitor_user_id=user_id,
    )
    if elf_location_section:
        assistant_place_section = elf_location_section

    populated_identity_template = prompt_builder.build_prompt(
        assistant_name=assistant_name,
        assistant_description=assistant_description,
        assistant_identity=assistant_identity,
        assistant_organization_links=render_organization_links_section(
            organization_links_from_identity(
                assistant_description=assistant_description,
                identity_documents=assistant_identity,
            )
        ),
        retrieved_memories=retrieved_memories,
        retrieved_knowledge=retrieved_knowledge,
        analyzed_traits=analyzed_traits,
        # The consolidated psychology of the target, and what the avatar is
        # feeling right now (see src/anubis/utils/psycho/).
        psychological_profile=psychological_profile_text,
        how_you_move=how_you_move_section,
        conversation_behaviour=conversation_behaviour_section,
        assistant_emotions=current_assistant_emotion_text or None,
        style_profile_str=style_profile_str,
        key_phrases_str=key_phrases_str,
        direct_quotes=direct_quotes,
        user_name=user_name,
        user_description=user_description,
        user_identity=user_identity,
        system_time=system_time,
        user_is_creator=user_is_creator,
        assistant_place=assistant_place_section,
        # Continuous learning sections (see src/anubis/utils/learning/).
        user_emotions=state.get("current_user_emotions") or "",
        user_engagement=learning_sections.user_engagement,
        user_feedback_messages=learning_sections.user_feedback_messages,
        positively_rated_messages=learning_sections.positively_rated_messages,
        negatively_rated_messages=learning_sections.negatively_rated_messages,
        # The stored summary comes first: ``observe_user`` refreshes the summary
        # on a detached task and writes only to the store, so the state key holds
        # whatever an older turn checkpointed and would otherwise win forever.
        current_conversation_sentiment=(
            learning_sections.current_conversation_sentiment
            or state.get("current_conversation_sentiment")
        ),
        conversation_sentiment_history=learning_sections.conversation_sentiment_history,
        what_feels_real=learning_sections.what_feels_real,
        user_preferences=learning_sections.user_preferences,
        user_address_preferences=learning_sections.user_address_preferences,
    )

    if getattr(runtime.context, "debug_system_prompt", None) == "TRUE":
        logger.info(f"populated_template: {populated_identity_template}")

    if getattr(runtime.context, "verbose", None) == "TRUE":
        logger.info(f"state['messages']: {state['messages']}")

    # The rendered template is split into the half that repeats unchanged on
    # every turn of a conversation and the per-turn ROLE half. OpenAI prompt
    # caching charges the longest identical PREFIX of a request at the cached
    # rate, so every capability section appended below — all of them fixed
    # text — is appended to the repeating half, and the ROLE half is put back
    # at the end of this function. Without the split, one per-turn ROLE in the
    # middle of the prompt pushed every capability section out of the cached
    # prefix and each turn paid the full rate for text that never changed.
    from src.anubis.utils.prompts.system_prompts import (
        PER_TURN_SECTION_START_KEY,
        ROLE_SECTION_OPENING_TAG,
    )

    rendered_identity_prompt = populated_identity_template.messages[0].content
    if ROLE_SECTION_OPENING_TAG in rendered_identity_prompt:
        system_message_str, role_after_opening_tag = rendered_identity_prompt.split(
            ROLE_SECTION_OPENING_TAG, 1
        )
        role_section_str = ROLE_SECTION_OPENING_TAG + role_after_opening_tag
    else:
        # A template edit that drops the tag must not drop the identity facts:
        # keep the rendered prompt whole and lose only the caching benefit.
        system_message_str = rendered_identity_prompt
        role_section_str = ""

    # What is true of THIS turn only — which machine is reachable, what is
    # waiting in the inbox, which files this message carries, what the
    # conversation partner is sharing right now. Kept apart from the fixed
    # capability sections below so the fixed sections stay contiguous, and
    # placed after all of them when the prompt is assembled.
    turn_status_str = ""

    # Data-analysis capability guidance, mirroring the ``think`` node's tool
    # gates exactly so the prompt never advertises tools the deep agent was
    # not given:
    # - one or more machines bound to THIS avatar → full analysis guidance plus
    #   the roster of connected machine names (the status block deliberately
    #   carries NO server address or directory paths — connection details must
    #   never surface in the conversation, though machine NAMES may, because the
    #   user chose those names);
    # - no connected machine but the conversing user OWNS this avatar → the small
    #   connect-on-request section (the connect_data_server tool is attached);
    # - otherwise (visitor on a shared avatar, or bound elsewhere) → nothing.
    from src.anubis.utils.prompts.system_prompts import (
        DATA_ANALYSIS_CAPABILITY_PROMPT,
        DATA_SERVER_CONNECT_PROMPT,
    )
    from src.anubis.utils.tools.data_analysis import bound_connections_for

    bound_mcp_connections = await bound_connections_for(
        runtime.store, user_id, assistant_id
    )
    assistant_metadata = (
        config.get("configurable", {}).get("assistant_ctx", {}).get("metadata", {})
    )
    avatar_owner_id = assistant_metadata.get("user_id")
    # The MCP capability is exclusive to the user's own personal avatar (owner
    # match AND the is_personal_avatar_of_creator flag) — mirror the think-node
    # gate so the prompt never claims a capability the tools will withhold.
    is_personal_avatar = (
        avatar_owner_id is not None
        and avatar_owner_id == user_id
        and assistant_metadata.get("is_personal_avatar_of_creator") is True
    )
    if bound_mcp_connections and is_personal_avatar:
        # A bound machine is either reachable from this API process right now
        # (a live relay socket, or a tunnel/local address) or offline. Only the
        # reachable machines receive tools in ``think``; the prompt must agree
        # with the tools, so the capability guidance is added only when at
        # least one machine is reachable, and the offline machines are named
        # as offline so the avatar neither invents results for the offline
        # machines nor claims the offline machines cannot be seen at all.
        online_connections = [
            connection for connection in bound_mcp_connections if connection.online
        ]
        offline_connections = [
            connection
            for connection in bound_mcp_connections
            if not connection.online
        ]
        if online_connections:
            system_message_str = system_message_str + DATA_ANALYSIS_CAPABILITY_PROMPT
        # Naming the connected machines in the prompt lets the avatar answer
        # "which of my machines can you see?" without spending a tool call, and
        # keeps the model from inventing a machine name that is not connected.
        online_machine_names = ", ".join(
            connection.device_label for connection in online_connections
        )
        offline_machine_names = ", ".join(
            connection.device_label for connection in offline_connections
        )
        if online_connections:
            presence_sentence = (
                "The Neural Nexus MCP data server is connected for this avatar "
                "and reachable right now on the following machines: "
                f"{online_machine_names}. "
            )
        else:
            presence_sentence = (
                "The Neural Nexus MCP data server is connected for this avatar, "
                "but none of the connected machines is reachable right now, so "
                "no file or data-analysis tool is available this turn. "
            )
        if offline_connections:
            presence_sentence += (
                "The following connected machines are offline right now and "
                f"cannot be reached this turn: {offline_machine_names}. When "
                "asked, say plainly that those machines are offline; never "
                "invent results for an offline machine. "
            )
        turn_status_str += (
            "\n<MCP_CONNECTION_STATUS>\n"
            + presence_sentence
            + "Confirm this plainly when asked, naming the machines. Never reveal "
            "any machine's address, port, transport, or host directory paths in "
            "a reply — the machine names above are the only connection detail "
            "that may appear in a reply.\n"
            "</MCP_CONNECTION_STATUS>\n"
        )
    elif is_personal_avatar:
        system_message_str = system_message_str + DATA_SERVER_CONNECT_PROMPT

    # Mailbox capability, gated identically to the think node's tool gate: the
    # personal avatar, and the accounts bound to it. Same three-way shape as the
    # data-analysis block above — connected mailboxes get the capability
    # guidance plus a status block naming them, an owner with none gets the
    # connect-on-request section, and anyone else gets nothing.
    #
    # A mailbox whose stored password has stopped working is still listed, with
    # its state, so the avatar can tell the owner which mailbox to reconnect
    # instead of silently behaving as though the mailbox did not exist.
    if is_personal_avatar:
        from src.anubis.utils.connected_accounts import (
            STATUS_CONNECTED,
            bound_accounts_for,
        )
        from src.anubis.utils.prompts.system_prompts import (
            CONNECT_MAILBOX_PROMPT,
            MAILBOX_CAPABILITY_PROMPT,
            PERSONAL_AVATAR_PLACE_TRAVEL_PROMPT,
            PHONE_SIP_CAPABILITY_PROMPT,
        )

        bound_mailboxes = [
            account
            for account in await bound_accounts_for(runtime.store, user_id, assistant_id)
            if account.get("kind") == "mailbox"
            and account.get("credential_mechanism") != "browser_session"
        ]
        if bound_mailboxes:
            system_message_str = system_message_str + MAILBOX_CAPABILITY_PROMPT
            # Naming the mailboxes lets the avatar answer "which of my accounts
            # can you see?" without spending a tool call, and keeps the model
            # from inventing an account name that is not connected. Addresses
            # are included because the owner supplied them and needs to tell two
            # of their own accounts apart; nothing else about the record is.
            mailbox_descriptions = ", ".join(
                f"{account.get('display_label')} ({account.get('account_address')})"
                + (
                    ""
                    if account.get("status") == STATUS_CONNECTED
                    else " — needs to be reconnected"
                )
                for account in bound_mailboxes
            )
            turn_status_str += (
                "\n<MAILBOX_STATUS>\n"
                "The following mailboxes are connected for this avatar: "
                f"{mailbox_descriptions}. Confirm this plainly when asked, "
                "naming the mailboxes. Never reveal a mailbox password, app "
                "password, or authentication token in a reply.\n"
                "</MAILBOX_STATUS>\n"
            )
        # Same gate as think: the connect prompt must not advertise a tool
        # that is not attached.
        from src.anubis.utils.connected_accounts.connection_tools import (
            should_offer_connection_tools,
        )

        if should_offer_connection_tools(
            state.get("messages") or [],
            context=runtime.context,
        ):
            system_message_str = system_message_str + CONNECT_MAILBOX_PROMPT
        system_message_str = system_message_str + PERSONAL_AVATAR_PLACE_TRAVEL_PROMPT
        bound_phone = [
            account
            for account in await bound_accounts_for(runtime.store, user_id, assistant_id)
            if account.get("kind") == "telephony"
        ]
        if bound_phone:
            from src.anubis.utils.phone.livekit_sip import platform_phone_number

            shared_number = platform_phone_number(runtime.context) or "the shared platform number"
            mobiles = ", ".join(
                str(
                    (account.get("transport") or {}).get("owner_mobile_e164")
                    or account.get("account_address")
                    or ""
                )
                for account in bound_phone
            )
            system_message_str = system_message_str + PHONE_SIP_CAPABILITY_PROMPT
            turn_status_str += (
                "\n<PHONE_STATUS>\n"
                f"Phone is connected. Verified mobile: {mobiles}. "
                f"Inbound: the conversation partner calls {shared_number} from that mobile. "
                "No private Neural Nexus number is assigned on this account. "
                "Never reveal LiveKit credentials or SIP trunk identifiers.\n"
                "</PHONE_STATUS>\n"
            )

        # Every connected account, by kind, plus the accounts whose sign-in
        # lapsed, so the avatar answers "what can you see?" without a tool
        # call and re-raises the card for a lapsed one. Labels and addresses
        # only; never a token, a cookie, or a server address.
        try:
            from src.anubis.utils.connected_accounts import get_provider
            from src.anubis.utils.connected_accounts.store import stale_accounts_for

            bound_all = await bound_accounts_for(runtime.store, user_id, assistant_id)
            stale_all = await stale_accounts_for(runtime.store, user_id, assistant_id)
            connected_lines = []
            for account in bound_all:
                provider = get_provider(str(account.get("provider") or ""))
                provider_name = provider.display_name if provider else account.get("provider")
                detail = account.get("display_label") or account.get("account_address") or ""
                connected_lines.append(f"{provider_name}: {detail}")
            stale_lines = []
            for account in stale_all:
                provider = get_provider(str(account.get("provider") or ""))
                provider_name = provider.display_name if provider else account.get("provider")
                stale_lines.append(
                    f"{provider_name}: {account.get('display_label') or ''} "
                    f"(provider name \"{account.get('provider')}\")"
                )
            turn_status_str += (
                "\n<CONNECTED_ACCOUNTS>\n"
                + (
                    "Connected for this avatar: " + "; ".join(connected_lines) + "."
                    if connected_lines
                    else "No accounts are connected for this avatar yet."
                )
                + (
                    " Need to be signed in again: " + "; ".join(stale_lines) + "."
                    if stale_lines
                    else ""
                )
                + "\n</CONNECTED_ACCOUNTS>\n"
            )
            kinds_present = {str(account.get("kind") or "") for account in bound_all}
            mechanisms_present = {
                str(account.get("credential_mechanism") or "") for account in bound_all
            }
            from src.anubis.utils.prompts.system_prompts import (
                CONNECTED_SITE_PROMPT,
                WEBSITE_PROMPT,
            )

            if "browser_session" in mechanisms_present:
                system_message_str = system_message_str + CONNECTED_SITE_PROMPT
            if "website" in kinds_present:
                system_message_str = system_message_str + WEBSITE_PROMPT
            try:
                from src.anubis.utils.analytics.system_prompt_fragments import (
                    BUSINESS_ANALYTICS_PROMPT,
                    DEVELOPMENT_ANALYTICS_PROMPT,
                    FINANCE_PROMPT,
                )

                system_message_str = system_message_str + BUSINESS_ANALYTICS_PROMPT
                if "bank" in kinds_present:
                    system_message_str = system_message_str + FINANCE_PROMPT
                if "developer" in kinds_present or bool(bound_mcp_connections):
                    system_message_str = system_message_str + DEVELOPMENT_ANALYTICS_PROMPT
            except ImportError:
                pass
        except Exception:
            logger.exception("Could not describe connected accounts in the prompt")

        # Custom connectors — the owner's own Model Context Protocol servers —
        # gated identically. Their tools are attached with the connector's name
        # as a prefix, so the block names each connector and its tool count and
        # nothing else: the server address and the access token never appear.
        from src.anubis.utils.prompts.system_prompts import CUSTOM_CONNECTOR_PROMPT

        bound_connectors = [
            account
            for account in await bound_accounts_for(runtime.store, user_id, assistant_id)
            if account.get("kind") == "mcp_server"
        ]
        if bound_connectors:
            system_message_str = system_message_str + CUSTOM_CONNECTOR_PROMPT
            connector_descriptions = ", ".join(
                f"{account.get('display_label')} "
                f"({len((account.get('transport') or {}).get('tool_names') or [])} tools)"
                for account in bound_connectors
            )
            turn_status_str += (
                "\n<CONNECTOR_STATUS>\n"
                "The following custom connectors are connected for this avatar: "
                f"{connector_descriptions}. Confirm this plainly when asked, naming "
                "the connectors. Never reveal a connector's server address or "
                "access token in a reply.\n"
                "</CONNECTOR_STATUS>\n"
            )

    # The owner talking to ANOTHER avatar they own reaches the personal avatar's
    # accounts, because the personal avatar is the owner's standing proxy and the
    # one place credentials live (see the brokering in ``graph.py``). The tools
    # are attached there; the prompt has to agree, or the avatar holds a calendar
    # it was never told about and goes on saying it cannot help. A visitor is
    # unaffected: the owner check below is false for them.
    owner_of_this_avatar = (
        avatar_owner_id is not None and avatar_owner_id == user_id
    )
    if owner_of_this_avatar and not is_personal_avatar:
        try:
            from src.anubis.utils.connected_accounts import (
                STATUS_CONNECTED,
                bound_accounts_for,
                get_provider,
            )
            from src.anubis.utils.personal_avatar import (
                personal_avatar_id_for_owner,
                read_personal_avatar_id,
            )
            from src.anubis.utils.prompts.system_prompts import (
                CONNECT_MAILBOX_PROMPT,
                MAILBOX_CAPABILITY_PROMPT,
            )
            from src.anubis.utils.runtime_handles import get_postgres_pool

            brokered_avatar_id = await read_personal_avatar_id(
                runtime.store, user_id
            ) or await personal_avatar_id_for_owner(get_postgres_pool(), user_id)
            if brokered_avatar_id:
                brokered_accounts = await bound_accounts_for(
                    runtime.store, user_id, brokered_avatar_id
                )
                connected_lines = []
                for account in brokered_accounts:
                    provider = get_provider(str(account.get("provider") or ""))
                    provider_name = (
                        provider.display_name if provider else account.get("provider")
                    )
                    detail = (
                        account.get("display_label")
                        or account.get("account_address")
                        or ""
                    )
                    connected_lines.append(f"{provider_name}: {detail}")
                if any(
                    account.get("kind") == "mailbox"
                    and account.get("status") == STATUS_CONNECTED
                    for account in brokered_accounts
                ):
                    system_message_str += MAILBOX_CAPABILITY_PROMPT
                from src.anubis.utils.connected_accounts.connection_tools import (
                    should_offer_connection_tools,
                )

                if should_offer_connection_tools(
                    state.get("messages") or [],
                    context=runtime.context,
                ):
                    system_message_str += CONNECT_MAILBOX_PROMPT
                turn_status_str += (
                    "\n<CONNECTED_ACCOUNTS>\n"
                    + (
                        "Connected for the conversation partner: "
                        + "; ".join(connected_lines)
                        + "."
                        if connected_lines
                        else "No accounts are connected for the conversation "
                        "partner yet."
                    )
                    + " These accounts belong to the conversation partner, who owns "
                    "this avatar, and this avatar may act on them on the "
                    "conversation partner's behalf.\n"
                    "</CONNECTED_ACCOUNTS>\n"
                )
        except Exception:  # noqa: BLE001 - a prompt section never fails a turn
            logger.debug(
                "Brokered account sections unavailable for the prompt", exc_info=True
            )

    # Making a plan: the owner of this avatar may ask for one, and the answer is
    # a real place at a real time written to a real calendar. Attached for any
    # avatar the conversation partner owns, mirroring where the place-finding
    # tool is attached in ``graph.py``.
    if owner_of_this_avatar:
        from src.anubis.utils.prompts.system_prompts import MAKING_PLANS_PROMPT

        system_message_str = system_message_str + MAKING_PLANS_PROMPT

    # Agent inbox — the personal avatar only. The count and the top subjects
    # are named so the avatar raises pending items at the start of a
    # conversation without spending a tool call, and never invents one.
    if is_personal_avatar:
        try:
            from src.anubis.utils.inbox.repository import (
                OPEN_STATES,
                get_inbox_repository,
            )
            from src.anubis.utils.prompts.system_prompts import INBOX_CAPABILITY_PROMPT

            inbox_repository = get_inbox_repository()
            if inbox_repository is not None:
                system_message_str = system_message_str + INBOX_CAPABILITY_PROMPT
                pending_items = await inbox_repository.list_items(
                    assistant_id=assistant_id, states=OPEN_STATES, limit=5
                )
                pending_count = await inbox_repository.count_open(assistant_id)
                if pending_count:
                    headlines = "; ".join(
                        f"{item.get('sender') or 'unknown sender'} — "
                        f"{item.get('subject') or '(no subject)'} "
                        f"[{item.get('decision') or 'notify'}]"
                        for item in pending_items
                    )
                    turn_status_str += (
                        "\n<INBOX_NOTIFICATIONS>\n"
                        f"{pending_count} item(s) are waiting for the conversation "
                        f"partner in the agent inbox: {headlines}. Mention them briefly "
                        "and offer to go through them.\n"
                        "</INBOX_NOTIFICATIONS>\n"
                    )
                else:
                    turn_status_str += (
                        "\n<INBOX_NOTIFICATIONS>\nNo items are waiting in the agent "
                        "inbox right now.\n</INBOX_NOTIFICATIONS>\n"
                    )
        except Exception:  # noqa: BLE001 - the inbox must never fail a turn
            logger.debug("Inbox status unavailable for the prompt", exc_info=True)

        # Group conversations — the rooms the avatar takes part in, and what is
        # waiting from them. Named here so the avatar can raise a waiting room
        # message without spending a tool call, and never invents one.
        try:
            from src.anubis.utils.groups.precedent import (
                list_channels,
                list_notifications,
            )

            # The rooms and their notifications are keyed under the avatar's
            # creator, which in this branch is the conversation partner.
            group_store = getattr(runtime, "store", None)
            creator_id = avatar_owner_id or user_id
            if group_store is not None and creator_id:
                channels = await list_channels(group_store, creator_id, assistant_id)
                waiting = await list_notifications(
                    group_store, creator_id, assistant_id, unread_only=True
                )
                if channels or waiting:
                    rooms = (
                        ", ".join(
                            f"{channel.get('platform')} {channel.get('channel_name') or channel.get('channel_id')}"
                            for channel in channels[:8]
                        )
                        or "none"
                    )
                    if waiting:
                        headlines = "; ".join(
                            f"{(entry.get('event') or {}).get('author_name') or 'someone'} in "
                            f"{entry.get('channel_name') or entry.get('channel_id')} "
                            f"[{entry.get('action') or 'notify'}]"
                            for entry in waiting[:5]
                        )
                        turn_status_str += (
                            "\n<GROUP_CONVERSATIONS>\n"
                            f"The conversation partner's avatar takes part in these rooms: {rooms}. "
                            f"{len(waiting)} message(s) from those rooms are waiting for a "
                            f"decision: {headlines}. Mention them briefly and offer to go "
                            "through them.\n"
                            "</GROUP_CONVERSATIONS>\n"
                        )
                    else:
                        turn_status_str += (
                            "\n<GROUP_CONVERSATIONS>\n"
                            f"The conversation partner's avatar takes part in these rooms: {rooms}. "
                            "Nothing from those rooms is waiting right now.\n"
                            "</GROUP_CONVERSATIONS>\n"
                        )
        except Exception:  # noqa: BLE001 - a room must never fail a turn
            logger.debug(
                "Group conversation status unavailable for the prompt", exc_info=True
            )

    # Learning from media in conversation — the avatar's creator only (the
    # same owner check the ``think`` node applies before attaching the tool;
    # the subscription tier is enforced when the tool runs). The files attached
    # to this turn are named so the model can pick them by filename; the bytes
    # stay in the endpoint's attachment record and never enter the prompt.
    if avatar_owner_id is not None and avatar_owner_id == user_id:
        try:
            from src.anubis.utils.prompts.system_prompts import (
                IDENTITY_MEDIA_UPDATE_PROMPT,
            )
            from src.anubis.utils.tools.identity.identity_media_tools import (
                should_offer_identity_media_update,
            )
            from src.api.chat_attachments import describe_turn_attachments

            attached = describe_turn_attachments(
                config.get("configurable", {}).get("thread_id")
            )
            if should_offer_identity_media_update(
                state.get("messages") or [], attached
            ):
                system_message_str = system_message_str + IDENTITY_MEDIA_UPDATE_PROMPT
                if attached:
                    attachment_lines = "; ".join(
                        f"{item['filename']} ({item['mime_type']}, {item['size_bytes']} bytes)"
                        for item in attached
                    )
                    turn_status_str += (
                        "\n<ATTACHED_MEDIA>\n"
                        f"Files attached to this turn: {attachment_lines}.\n"
                        "</ATTACHED_MEDIA>\n"
                    )
                else:
                    turn_status_str += (
                        "\n<ATTACHED_MEDIA>\nNo files are attached to this turn.\n"
                        "</ATTACHED_MEDIA>\n"
                    )
        except Exception:  # noqa: BLE001 - the block must never fail a turn
            logger.debug("Attached-media block unavailable for the prompt", exc_info=True)

    # Ambient vision: once the conversation partner shares a webcam or a screen,
    # the thread carries hidden ``[AMBIENT_OBSERVATION ...]`` turns.
    # The capability block explains those turns to the model; a thread without
    # any observation keeps its prompt unchanged.
    try:
        from src.anubis.utils.ambient.observations import (
            ambient_details,
            build_live_shares_block,
            is_ambient_observation,
            is_speech_observation,
        )
        from src.anubis.utils.prompts.system_prompts import (
            AMBIENT_VISION_CAPABILITY_PROMPT,
            SPOKEN_ROOM_CAPABILITY_PROMPT,
            SPOKEN_ROOM_PERSONAL_AVATAR_PROMPT,
        )
        from src.anubis.utils.tools.vision.look_tools import (
            normalize_live_shares,
            peekable_sources,
        )
        from src.anubis.utils.voice.speakers import spoken_turn_of

        thread_messages = state.get("messages") or []
        seen_scene = any(
            is_ambient_observation(message)
            and not is_speech_observation(ambient_details(message) or {})
            for message in thread_messages
        )
        heard_speech = any(spoken_turn_of(message) for message in thread_messages)
        # The accessibility switch, as the browser reported it this turn.
        from src.anubis.utils.tools.vision.accessibility_tools import (
            NARRATION_ON,
            build_scene_narration_block,
            normalize_scene_narration_state,
        )

        scene_narration_on = (
            normalize_scene_narration_state(
                (config or {}).get("configurable", {}).get("scene_narration")
            )
            == NARRATION_ON
        )
        # Which way the switch is set and how often a reading arrives. Said
        # here, on every turn a browser reports the field, because the
        # set_scene_narration description has to read the same on every turn
        # for the request's cached prefix to survive, and the avatar still has
        # to know the current setting before answering a request to change it.
        turn_status_str = turn_status_str + build_scene_narration_block(
            (config or {}).get("configurable", {}).get("scene_narration"),
            (config or {}).get("configurable", {}).get("scene_narration_seconds"),
        )
        # Narration switched on ahead of the first observation still needs the
        # capability block: the observations are seconds away, and the first
        # one must not be read as a scene the assistant chose to bring up.
        if seen_scene or scene_narration_on:
            system_message_str = system_message_str + AMBIENT_VISION_CAPABILITY_PROMPT
        if heard_speech:
            system_message_str = system_message_str + SPOKEN_ROOM_CAPABILITY_PROMPT
            # Whose voice the unlabelled lines are depends on whether this
            # avatar is a portrait of the person at the microphone. On their
            # own avatar their words are the avatar's own intentions; on
            # anybody else's avatar they are a conversation partner talking.
            # Saying the first of somebody else's avatar is how a person's own
            # question comes back to them in the avatar's name.
            speaking_avatar_metadata = (
                (config or {}).get("configurable", {}).get("assistant_ctx", {}) or {}
            ).get("metadata", {}) or {}
            if (
                speaking_avatar_metadata.get("is_personal_avatar_of_creator") is True
                and speaking_avatar_metadata.get("user_id") is not None
                and speaking_avatar_metadata.get("user_id") == user_id
            ):
                system_message_str = (
                    system_message_str + SPOKEN_ROOM_PERSONAL_AVATAR_PROMPT
                )

        # What is shared THIS MOMENT, as against what the thread's observations
        # describe. Without this the avatar reads an observation of a screen the
        # conversation partner stopped sharing as a description of that screen
        # now — the thread keeps every observation and none of them expire.
        live_sources = normalize_live_shares(
            (config or {}).get("configurable", {}).get("live_shares")
        )
        # The look is offered only when the tool is actually attached. An
        # ambient observation turn carries its own fresh frame and is given no
        # look tool (see ``graph.py``), so it must not be told to call one.
        from src.anubis.utils.runtime_handles import get_deep_agent_checkpointer

        answering_an_observation = bool(
            thread_messages and is_ambient_observation(thread_messages[-1])
        )
        # The same two conditions ``graph.py`` gates the tool on, so the prompt
        # never tells the avatar to call a tool this turn was not given.
        may_control_shares = bool(
            (config or {}).get("configurable", {}).get("may_control_shares")
        )
        peekable = peekable_sources(
            (config or {}).get("configurable", {}).get("peekable_shares"),
            may_control_shares=may_control_shares,
        )
        from src.anubis.utils.tools.minecraft.minecraft_body_tools import (
            minecraft_body_is_enabled as minecraft_body_gate_is_enabled,
            minecraft_body_is_live as minecraft_body_reported_live,
        )
        from src.anubis.utils.tools.vision.look_tools import (
            minecraft_turn_asks_to_see,
        )

        minecraft_body_withholds_look = (
            minecraft_body_gate_is_enabled(runtime.context)
            and minecraft_body_reported_live(
                (config or {}).get("configurable", {}).get("minecraft_body")
            )
            and not minecraft_turn_asks_to_see(thread_messages)
        )
        look_is_attached = (
            not answering_an_observation
            and not minecraft_body_withholds_look
            and get_deep_agent_checkpointer() is not None
            and (
                bool(live_sources)
                or seen_scene
                or may_control_shares
                or bool(peekable)
            )
        )
        turn_status_str = turn_status_str + build_live_shares_block(
            live_sources,
            thread_messages,
            can_look_now=look_is_attached,
            may_control_shares=may_control_shares and look_is_attached,
            peekable_sources=peekable if look_is_attached else [],
            scene_narration_on=scene_narration_on,
        )
    except Exception:  # noqa: BLE001 - the block must never fail a turn
        logger.debug("Ambient-vision block unavailable for the prompt", exc_info=True)

    try:
        from src.anubis.utils.tools.minecraft.minecraft_body_tools import (
            build_minecraft_body_block,
            minecraft_body_is_enabled,
            minecraft_body_is_live,
        )
        from src.anubis.utils.ambient.observations import is_ambient_observation

        minecraft_configurable = (config or {}).get("configurable", {}) or {}
        if minecraft_body_is_enabled(runtime.context) and minecraft_body_is_live(
            minecraft_configurable.get("minecraft_body")
        ):
            thread_messages = state.get("messages") or []
            answering_an_observation = bool(
                thread_messages and is_ambient_observation(thread_messages[-1])
            )
            turn_status_str = turn_status_str + build_minecraft_body_block(
                world_snapshot=str(
                    minecraft_configurable.get("minecraft_world") or ""
                ),
                tool_is_attached=not answering_an_observation,
            )
    except Exception:  # noqa: BLE001 - the block must never fail a turn
        logger.debug("Minecraft body block unavailable for the prompt", exc_info=True)

    harvest_instruction = conversation_suggestion_harvest_system_instruction(
        last_message_text
    )
    if harvest_instruction:
        turn_status_str = turn_status_str + harvest_instruction

    # Assemble in order of how often each part changes: the fixed instructions
    # and capability sections, then this turn's status blocks, then the ROLE
    # half carrying identity facts, retrieved memories, quotes and the system
    # time. That order is what makes the long stretch above cacheable from one
    # turn to the next.
    per_turn_section_start = len(system_message_str)
    system_message_str = system_message_str + turn_status_str + role_section_str

    # Token usage is estimated when token usage occurs: the FINAL system prompt
    # is now assembled (including any data-analysis capability guidance appended
    # just above), so measure the prompt's tokens manually NOW and cache the
    # measurement for the message endpoints' pre-request input-token estimate.
    record_system_prompt_token_estimate(user_id, assistant_id, system_message_str)

    # Estimation builds this prompt with a lightweight SimpleNamespace that only
    # carries assistant_ctx / user_ctx. Use getattr so a missing
    # debug_system_prompt cannot fail-closed the pre-request token estimate.
    if getattr(runtime.context, "debug_system_prompt", None) == "TRUE":
        _write_dev_system_prompt(system_message_str, runtime)
    

    # Replace-snapshots: each persisted doc channel becomes exactly the merged,
    # de-duplicated, (memory-only) salience-pruned set built above — instead of the
    # default append, which would accumulate stale/edited/deleted copies across turns.
    input_update = {
        "user_identity_documents": {"op": "replace", "docs": user_identity},
        "assistant_identity_documents": {"op": "replace", "docs": assistant_identity},
        "recalled_memory_documents": {"op": "replace", "docs": retrieved_memories},
        "system_message": [
            SystemMessage(
                content=system_message_str,
                id="00000000-0000-0000-0000-0000000000000",
                # Where the per-turn sections begin, so the deep agent can send
                # the fixed text and the per-turn text as two messages (see
                # ``PER_TURN_SECTION_START_KEY``).
                additional_kwargs={PER_TURN_SECTION_START_KEY: per_turn_section_start},
            )
        ],
    }

    return input_update


async def load_consciousness(
    state: GlobalState, config: RunnableConfig, runtime: Runtime[GlobalContext]
):
    """Outer-graph node wrapper around :func:`_build_consciousness_system_message_update`.

    Thin shim — all logic lives in the helper so the in-agent
    ``load_consciousness`` tool can share the exact same prompt-building path
    without duplicating the store reads.
    """
    _name_facts_state_value_of_latest_build.set(None)
    input_update = await _build_consciousness_system_message_update(state, config, runtime)
    name_facts_state_value = _name_facts_state_value_of_latest_build.get()
    if name_facts_state_value:
        input_update["name_facts_learned_in_turn"] = name_facts_state_value
    return input_update


async def build_system_message_outside_graph(
    store, assistant_config: dict, latest_message_text: str
) -> SystemMessage:
    """Build the real system message with store reads only, outside the graph.

    The returned ``SystemMessage`` is the message ``load_consciousness`` writes
    to the state: the full prompt text, with the offset where the per-turn
    sections begin in ``additional_kwargs`` (``PER_TURN_SECTION_START_KEY``).
    No model is called. The pre-request token estimate and the conversation
    replay evaluation both build the prompt through this function, so both
    read exactly the prompt a real turn would send. ``assistant_config`` is
    described on ``build_system_prompt_text_for_estimation``.
    """
    from types import SimpleNamespace

    configurable = assistant_config.get("configurable") or {}
    user_id = configurable.get("user_id")
    assistant_id = configurable.get("assistant_id")
    if not user_id or not assistant_id:
        raise ValueError(
            "Building the system message requires configurable.user_id and "
            "configurable.assistant_id in the assistant config."
        )

    synthetic_state: dict = {
        "messages": [HumanMessage(content=latest_message_text or "")],
        "user_state": {"user_id": user_id},
        "assistant_state": {"assistant_id": assistant_id},
        "skip_name_learning": True,
    }
    # ``_build_consciousness_system_message_update`` also reads optional
    # ``runtime.context.debug_system_prompt`` via getattr (safe when absent).
    # A lightweight stand-in with assistant_ctx / user_ctx is enough here.
    stand_in_context = SimpleNamespace(
        assistant_ctx=configurable.get("assistant_ctx") or {},
        user_ctx=configurable.get("user_ctx") or {},
    )
    runtime_stand_in = SimpleNamespace(
        store=store,
        context=stand_in_context,
    )
    input_update = await _build_consciousness_system_message_update(
        synthetic_state, assistant_config, runtime_stand_in
    )
    system_message: SystemMessage = input_update["system_message"][0]
    return system_message


async def build_system_prompt_text_for_estimation(
    store, assistant_config: dict, latest_message_text: str
) -> str:
    """Build the real system prompt purely to MEASURE the prompt's tokens.

    The message endpoints' pre-request estimate must reflect the actual
    system prompt (identity documents, recalled memories, style profile) —
    not a guessed constant. When the system-prompt estimate cache holds no
    fresh measurement for a (user, avatar) pair, the endpoint calls this
    builder: the exact same prompt-building path as ``load_consciousness``
    (only store reads — no model call), driven by a minimal synthetic state,
    with the measurement recorded into the cache as a side effect of the
    build. The caller treats any failure as fail-closed (HTTP 422), because
    nothing unestimated may reach a model.

    ``assistant_config`` is the endpoint's LangGraph config dict
    (``app_metadata.assistant_config`` merged with the request's updates);
    the builder needs ``configurable.user_id``, ``configurable.assistant_id``,
    ``configurable.assistant_ctx`` (including ``metadata.user_id``, the
    creator), and optionally ``configurable.user_ctx``.
    """
    system_message = await build_system_message_outside_graph(
        store, assistant_config, latest_message_text
    )
    return str(system_message.content)
