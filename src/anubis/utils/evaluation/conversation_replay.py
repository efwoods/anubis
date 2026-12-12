"""Teacher-forced replay: generate the avatar's next turn at a real position.

A replay gives the model the REAL turns of an episode up to one position and
asks for the next turn of the avatar only. One model call yields one data
point, no model plays the conversation partner, and an early mistake cannot
carry into later turns, because every position starts from the real
conversation.

The system prompt is the production prompt, built with store reads only by
``build_system_message_outside_graph``, then adjusted for the replay:

- the sections about the signed-in account are emptied, because the
  conversation partner of a replay is the guest of the episode and not the
  account that runs the evaluation;
- ``System Time`` is fixed, so an unchanged prompt has an unchanged cache key;
- a ``CURRENT SITUATION`` section states that the avatar is hosting the
  conversation.

A ``PromptVariant`` then drops, replaces or appends named sections. Dropping
one section at a time is how the effect of a section on behaviour is measured,
and a replaced or appended section is how a prompt change is tried before the
change is written into the production template.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from src.anubis.utils.evaluation.conversation_behaviour import (
    CONVERSATION_ACT_SYSTEM_PROMPT,
    ActLabellingItem,
    ConversationActBatch,
    act_labelling_human_message,
    labels_by_item_number,
)
from src.anubis.utils.evaluation.conversation_corpus import (
    ConversationEpisode,
    ReplayContext,
)
from src.anubis.utils.evaluation.evaluation_call_cache import (
    EvaluationCallCache,
    call_key,
)

REPLAY_PROMPT_VERSION = 1
FIXED_SYSTEM_TIME = "2026-01-01T12:00:00+00:00"
SITUATION_SECTION_TITLE = "CURRENT SITUATION"
BASE_MODEL_VARIANT_NAME = "base_model"
AVATAR_VARIANT_NAME = "avatar"

# Sections of the ROLE that describe the signed-in account. In a replay the
# signed-in account is the administrator running the evaluation, so the text
# of these sections would describe the wrong conversation partner.
ACCOUNT_SECTIONS: Tuple[str, ...] = (
    "HOW THE USER WANTS TO BE ADDRESSED",
    "CURRENT USER",
    "USER EMOTIONS",
    "USER ENGAGEMENT",
    "USER FEEDBACK MESSAGES",
    "AVATAR MESSAGES THE USER RATED POSITIVELY",
    "AVATAR MESSAGES THE USER RATED NEGATIVELY",
    "SENTIMENT SUMMARY OF THE CURRENT CONVERSATION",
    "HISTORY OF SENTIMENT SUMMARIES FROM PAST CONVERSATIONS",
    "WHAT FEELS REAL TO THE USER",
    "USER PREFERENCES AND COMMUNICATION STYLE",
    "RETRIEVED MEMORIES",
)

_OLDER_TURN_CHARACTERS = 1500
_LATEST_PARTNER_TURN_CHARACTERS = 6000
_RETRIEVAL_QUERY_CHARACTERS = 2000


@dataclass(frozen=True)
class PromptVariant:
    """One named change to the replay prompt.

    ``dropped_sections`` and ``replaced_sections`` name either a ROLE section
    by the title between the ``===`` marks (``DIRECT QUOTES``) or a tagged
    block by the tag (``STYLE``). ``appended_role_sections`` adds new titled
    sections at the end of the ROLE. ``uses_avatar_prompt`` False is the
    unmodified base model: no avatar prompt at all, only the name of the
    person and the situation.
    """

    name: str
    uses_avatar_prompt: bool = True
    dropped_sections: Tuple[str, ...] = ()
    replaced_sections: Dict[str, str] = field(default_factory=dict)
    appended_role_sections: Dict[str, str] = field(default_factory=dict)


def parse_prompt_variant(specification: str) -> PromptVariant:
    """Read a variant from the command line.

    ``avatar`` is the production prompt. ``base_model`` is the model with no
    avatar prompt. ``drop:DIRECT QUOTES`` drops one section (several sections
    separated by commas). ``file:<path>`` reads a JSON file with the optional
    keys ``name``, ``uses_avatar_prompt``, ``dropped_sections``,
    ``replaced_sections`` and ``appended_role_sections``.
    """
    if specification == AVATAR_VARIANT_NAME:
        return PromptVariant(name=AVATAR_VARIANT_NAME)
    if specification == BASE_MODEL_VARIANT_NAME:
        return PromptVariant(name=BASE_MODEL_VARIANT_NAME, uses_avatar_prompt=False)
    if specification.startswith("drop:"):
        sections = tuple(
            section.strip() for section in specification[5:].split(",") if section.strip()
        )
        if not sections:
            raise ValueError("drop: needs at least one section name")
        return PromptVariant(
            name="drop_" + "_and_".join(section.lower().replace(" ", "_") for section in sections),
            dropped_sections=sections,
        )
    if specification.startswith("file:"):
        with open(specification[5:], encoding="utf-8") as variant_file:
            record = json.load(variant_file)
        return PromptVariant(
            name=str(record.get("name") or "file_variant"),
            uses_avatar_prompt=bool(record.get("uses_avatar_prompt", True)),
            dropped_sections=tuple(record.get("dropped_sections") or ()),
            replaced_sections=dict(record.get("replaced_sections") or {}),
            appended_role_sections=dict(record.get("appended_role_sections") or {}),
        )
    raise ValueError(
        f"Unknown prompt variant {specification!r}; expected avatar, base_model, "
        "drop:<section>[,<section>] or file:<path>"
    )


# ---------------------------------------------------------------------------
# Section edits
# ---------------------------------------------------------------------------


def _role_section_pattern(title: str) -> re.Pattern[str]:
    return re.compile(
        r"(=== " + re.escape(title) + r" ===\n)(.*?)(?=\n=== |\nSystem Time:|\n</ROLE>|\Z)",
        re.DOTALL,
    )


def _tagged_block_pattern(tag: str) -> re.Pattern[str]:
    return re.compile(r"<" + re.escape(tag) + r">\n?(.*?)</" + re.escape(tag) + r">", re.DOTALL)


def section_is_present(prompt_text: str, name: str) -> bool:
    return bool(
        _role_section_pattern(name).search(prompt_text)
        or _tagged_block_pattern(name).search(prompt_text)
    )


def replace_section(prompt_text: str, name: str, body: str) -> str:
    """Replace the body of every section or tagged block called ``name``.

    A name that matches nothing leaves the text unchanged, so one variant can
    be applied to the fixed part and to the per-turn part of the prompt.
    """
    role_pattern = _role_section_pattern(name)
    if role_pattern.search(prompt_text):
        return role_pattern.sub(lambda match: match.group(1) + body + "\n", prompt_text)
    tag_pattern = _tagged_block_pattern(name)
    if tag_pattern.search(prompt_text):
        return tag_pattern.sub(lambda match: f"<{name}>\n{body}\n</{name}>", prompt_text)
    return prompt_text


def append_role_section(prompt_text: str, title: str, body: str) -> str:
    """Add a titled section at the end of the ROLE, ahead of ``System Time``."""
    section = f"=== {title} ===\n{body}\n"
    for anchor in ("\nSystem Time:", "\n</ROLE>"):
        position = prompt_text.rfind(anchor)
        if position >= 0:
            return prompt_text[:position] + "\n" + section + prompt_text[position:]
    return prompt_text.rstrip("\n") + "\n\n" + section


def situation_text(avatar_name: str, guest_name: str) -> str:
    guest = guest_name.strip() or "a guest"
    return (
        f"{avatar_name} is hosting a long-form recorded conversation. The conversation "
        f"partner is the guest of {avatar_name}: {guest}. Every user message is a turn "
        f"spoken by the guest. Reply with the next spoken turn of {avatar_name} as the "
        "host, and with nothing else."
    )


def replay_system_parts(
    system_prompt_text: str,
    per_turn_section_start: int | None,
    *,
    variant: PromptVariant,
    avatar_name: str,
    guest_name: str,
) -> Tuple[str, str]:
    """Return the fixed part and the per-turn part of the replay prompt.

    The fixed part is identical for every position of a run, so the provider
    serves the fixed part from the provider's prompt cache. The per-turn part
    is empty when the offset is unknown or when the variant is the base model.
    """
    situation = situation_text(avatar_name, guest_name)
    if not variant.uses_avatar_prompt:
        base_prompt = f"You are {avatar_name}.\n\n=== {SITUATION_SECTION_TITLE} ===\n{situation}\n"
        for title, body in variant.appended_role_sections.items():
            base_prompt += f"\n=== {title} ===\n{body}\n"
        return base_prompt, ""
    if per_turn_section_start is not None and 0 < per_turn_section_start < len(system_prompt_text):
        fixed_part = system_prompt_text[:per_turn_section_start]
        per_turn_part = system_prompt_text[per_turn_section_start:]
    else:
        fixed_part, per_turn_part = system_prompt_text, ""

    def edited(part: str) -> str:
        for section in ACCOUNT_SECTIONS:
            part = replace_section(part, section, "")
        part = replace_section(part, "CURRENT USER NAME", guest_name.strip() or "Guest")
        part = re.sub(r"System Time: [^\n]*", f"System Time: {FIXED_SYSTEM_TIME}", part)
        for section in variant.dropped_sections:
            part = replace_section(part, section, "")
        for section, body in variant.replaced_sections.items():
            part = replace_section(part, section, body)
        return part

    fixed_part = edited(fixed_part)
    per_turn_part = edited(per_turn_part)
    role_part_is_per_turn = bool(per_turn_part)
    appended = {SITUATION_SECTION_TITLE: situation, **variant.appended_role_sections}
    for title, body in appended.items():
        if role_part_is_per_turn:
            per_turn_part = append_role_section(per_turn_part, title, body)
        else:
            fixed_part = append_role_section(fixed_part, title, body)
    return fixed_part, per_turn_part


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


def _tail(text: str, characters: int) -> str:
    text = (text or "").strip()
    if len(text) <= characters:
        return text
    return "[...] " + text[-characters:]


def retrieval_query_for(episode: ConversationEpisode, context: ReplayContext) -> str:
    """The text the prompt builder retrieves by: the end of the latest guest turn."""
    return _tail(episode.turns[context.turn_index - 1].text, _RETRIEVAL_QUERY_CHARACTERS)


def replay_history(
    episode: ConversationEpisode, context: ReplayContext, *, maximum_context_turns: int
) -> List[Dict[str, str]]:
    """The real turns before the position, as role and content pairs.

    At most ``maximum_context_turns`` turns are kept. The latest guest turn is
    kept nearly whole and each older turn is cut to the end of the turn, which
    bounds the price of a position inside a long episode.
    """
    first_index = max(0, context.turn_index - maximum_context_turns)
    history: List[Dict[str, str]] = []
    for turn_index in range(first_index, context.turn_index):
        turn = episode.turns[turn_index]
        limit = (
            _LATEST_PARTNER_TURN_CHARACTERS
            if turn_index == context.turn_index - 1
            else _OLDER_TURN_CHARACTERS
        )
        history.append({"role": turn.role, "content": _tail(turn.text, limit)})
    return history


def replay_request_messages(
    fixed_part: str, per_turn_part: str, history: Sequence[Dict[str, str]]
) -> List[Dict[str, str]]:
    """Lay the request out as production does.

    The fixed system text comes first, then the conversation so far, then the
    per-turn system text immediately ahead of the newest guest turn (the
    layout of ``DynamicConsciousnessPromptMiddleware``).
    """
    messages: List[Dict[str, str]] = [{"role": "system", "content": fixed_part}]
    earlier_turns = list(history[:-1])
    newest_turn = list(history[-1:])
    messages.extend(earlier_turns)
    if per_turn_part:
        messages.append({"role": "system", "content": per_turn_part})
    messages.extend(newest_turn)
    return messages


def estimated_token_count(messages: Sequence[Dict[str, str]]) -> int:
    """A rough token count for the dry run: one token for every four characters."""
    return sum(len(message["content"]) for message in messages) // 4


# ---------------------------------------------------------------------------
# Model calls
# ---------------------------------------------------------------------------


def _usage_of(response: Any) -> Dict[str, int]:
    usage = dict(getattr(response, "usage_metadata", None) or {})
    details = dict(usage.get("input_token_details") or {})
    return {
        "prompt_tokens": int(usage.get("input_tokens") or 0),
        "completion_tokens": int(usage.get("output_tokens") or 0),
        "cached_prompt_tokens": int(details.get("cache_read") or 0),
        "cache_write_tokens": int(details.get("cache_creation") or 0),
    }


def _price_of(usage: Dict[str, int], *, model_name: str, context: Any) -> float:
    from src.anubis.utils.billing.metering import price_model_token_usage

    return float(
        price_model_token_usage(
            model_name,
            context,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            cached_prompt_tokens=usage["cached_prompt_tokens"],
            cache_write_tokens=usage["cache_write_tokens"],
        )
    )


def build_reply_model(context: Any, *, model_name: str | None = None) -> Tuple[Any, str]:
    """The inference model with the sampling settings of the production reply path."""
    from langchain_openai import ChatOpenAI

    from src.anubis.utils.model import openai_sampling_parameters

    resolved_model_name = model_name or context.model
    model = ChatOpenAI(
        model=resolved_model_name,
        base_url=context.llm_provider_base_url,
        api_key=context.llm_provider_api_key,
        **openai_sampling_parameters(resolved_model_name),
    )
    return model, resolved_model_name


def build_labelling_model(context: Any) -> Tuple[Any, str]:
    """The classification model, returning the parsed labels and the raw usage."""
    from langchain_openai import ChatOpenAI

    model_name = context.classification_model
    model = ChatOpenAI(
        model=model_name,
        base_url=context.classification_model_base_url or context.llm_provider_base_url,
        api_key=context.classification_model_api_key or context.llm_provider_api_key,
    )
    return model.with_structured_output(ConversationActBatch, include_raw=True), model_name


def generation_key_payload(
    messages: Sequence[Dict[str, str]], *, model_name: str, sample_index: int
) -> Dict[str, Any]:
    from src.anubis.utils.model import openai_sampling_parameters

    return {
        "replay_prompt_version": REPLAY_PROMPT_VERSION,
        "model": model_name,
        "sampling": openai_sampling_parameters(model_name),
        "messages": list(messages),
        "sample_index": sample_index,
    }


async def generate_turn(
    messages: Sequence[Dict[str, str]],
    *,
    cache: EvaluationCallCache,
    reply_model: Any,
    model_name: str,
    context: Any,
    sample_index: int,
) -> Dict[str, Any]:
    """Generate one turn, from the cache when the same call was paid for before."""

    async def paid_call() -> Tuple[Dict[str, Any], float]:
        response = await reply_model.ainvoke(
            [(message["role"], message["content"]) for message in messages],
            config={"callbacks": [], "tags": ["conversation_replay"]},
        )
        content = response.content
        if isinstance(content, list):
            content = "".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            )
        usage = _usage_of(response)
        cost_usd = _price_of(usage, model_name=model_name, context=context)
        return {"text": str(content).strip(), "usage": usage, "cost_usd": cost_usd}, cost_usd

    return await cache.call(
        kind="replay_generation",
        key_payload=generation_key_payload(
            messages, model_name=model_name, sample_index=sample_index
        ),
        paid_call=paid_call,
    )


async def label_conversation_acts(
    items: Sequence[ActLabellingItem],
    *,
    cache: EvaluationCallCache,
    labelling_model: Any,
    model_name: str,
    context: Any,
    batch_size: int = 20,
    concurrency: int = 4,
) -> List[str | None]:
    """Label every item with one conversation act; a real turn is labelled once, ever.

    Each item is cached on the item's own content, so the real turn of a
    position is paid for in the first run and read from the cache in every
    later run. Only the items the cache does not hold are sent, ``batch_size``
    items to a call.
    """
    labels: List[str | None] = [None] * len(items)
    keys = [
        call_key({"kind": "conversation_act", **item.key_payload(model_name=model_name)})
        for item in items
    ]
    missing_indices: List[int] = []
    seen_missing_keys: Dict[str, int] = {}
    duplicate_of: Dict[int, int] = {}
    for index, key in enumerate(keys):
        cached_record = cache.read(key)
        if cached_record is not None:
            labels[index] = cached_record.get("conversation_act")
        elif key in seen_missing_keys:
            duplicate_of[index] = seen_missing_keys[key]
        else:
            seen_missing_keys[key] = index
            missing_indices.append(index)

    semaphore = asyncio.Semaphore(concurrency)

    async def label_batch(batch_indices: List[int]) -> None:
        async with semaphore:
            cache.require_budget()
            batch_items = [items[index] for index in batch_indices]
            response = await labelling_model.ainvoke(
                [
                    ("system", CONVERSATION_ACT_SYSTEM_PROMPT),
                    ("human", act_labelling_human_message(batch_items)),
                ],
                config={"callbacks": [], "tags": ["conversation_act_labelling"]},
            )
            parsed = response.get("parsed") if isinstance(response, dict) else None
            raw = response.get("raw") if isinstance(response, dict) else None
            cost_usd = _price_of(_usage_of(raw), model_name=model_name, context=context)
            cache.record_paid_call(cost_usd)
            if not isinstance(parsed, ConversationActBatch):
                return
            batch_labels = labels_by_item_number(parsed, len(batch_items))
            for index, label in zip(batch_indices, batch_labels, strict=True):
                if label is None:
                    continue
                labels[index] = label
                cache.write(
                    keys[index],
                    kind="conversation_act",
                    record={"conversation_act": label},
                    cost_usd=cost_usd / len(batch_items),
                )

    batches = [
        missing_indices[start : start + batch_size]
        for start in range(0, len(missing_indices), batch_size)
    ]
    await asyncio.gather(*(label_batch(batch) for batch in batches))
    for index, original_index in duplicate_of.items():
        labels[index] = labels[original_index]
    return labels
