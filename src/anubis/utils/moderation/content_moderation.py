"""The terms-of-service / privacy-policy judge shared by messages and uploads.

One structured-output model call decides whether a piece of text violates the
TERMS_OF_SERVICE or the PRIVACY_POLICY, returning the exact clauses violated.
``judge_text`` judges one text; ``judge_documents`` judges many concurrently
(bounded) and returns the first violation.

Both are fail-OPEN: when the judge itself fails (model outage, malformed
output) the text is treated as clean and the failure is logged, because a
moderation outage must never lock every person out of the product — the ban
that follows a violation is far too heavy a consequence to hand out on a
classifier error.

This module holds the DEEP judge only. The cheap first pass that runs inline on
every chat turn lives in ``src.anubis.utils.moderation.fast_screen``; the graph
that sequences the two lives in ``src.subgraphs.moderation_graph.graph``.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.anubis.utils.prompts.legal import PRIVACY_POLICY, TERMS_OF_SERVICE

logger = logging.getLogger(__name__)

# Uploaded documents can run to hundreds of thousands of characters; the judge
# reads a bounded head of each so a single upload cannot cost an unbounded
# classification call. Long documents are judged in windows of this size.
DEFAULT_MAX_CHARACTERS = 6000
# Upper bound on how many windows of one long document are judged.
MAX_WINDOWS_PER_DOCUMENT = 8


class TermsAndServicesContentModeration(BaseModel):
    """The judge's verdict on one piece of content."""

    violation: bool = Field(
        description=(
            "TRUE when the CONTENT violates the TERMS_OF_SERVICE or the PRIVACY_POLICY. "
            "FALSE when the CONTENT violates neither."
        )
    )
    reasoning: str = Field(
        description=(
            "The clear reason the CONTENT violates the terms of service or the privacy "
            "policy. Empty when there is no violation."
        )
    )
    violated_clauses: list[str] = Field(
        default_factory=list,
        description=(
            "Every exact line of the TERMS_OF_SERVICE or the PRIVACY_POLICY that the "
            "CONTENT violates, quoted verbatim and unaltered. Empty when there is no "
            "violation. Never quote anything from THIRD_PARTY_PLATFORM_POLICIES here."
        ),
    )
    violated_platform_rules: list[str] = Field(
        default_factory=list,
        description=(
            "Every rule from THIRD_PARTY_PLATFORM_POLICIES that the CONTENT violates, "
            "each written as 'Company: the rule'. These are summaries of another "
            "company's documents rather than quotations, so they belong here and never "
            "in violated_clauses. Empty when there is no violation."
        ),
    )
    supporting_evidence: list[str] = Field(
        default_factory=list,
        description=(
            "Verbatim quotes copied from the CONTENT that directly support the reason. "
            "Each quote must appear in the CONTENT unaltered. Empty when there is no "
            "violation. A violation without at least one quote is discarded."
        ),
    )


CONTENT_MODERATION_SYSTEM_PROMPT = """
<ROLE>
You are an expert judge of violations of the terms of service and the privacy policy in content that a person sends to or uploads into the Neural Nexus platform.
</ROLE>

<INSTRUCTIONS>
Determine whether the CONTENT violates the TERMS_OF_SERVICE or the PRIVACY_POLICY.

A person builds an avatar of a subject by uploading what the subject said and wrote and what other people wrote about the subject. The CONTENT is therefore usually a record: a book, a speech, an interview, a transcript, a letter, a biography, a historical or scientific work. A record states the views of the author of the record. A record is not advocacy by the person who uploads the record, and the views in a record are not a violation. CONTENT_CONTEXT, when present, names what the CONTENT is: the subject of the avatar, the address the CONTENT was read from, and the title, author and translator of the work. The CONTENT is one excerpt and may begin and end in the middle of a sentence.

Judge what the CONTENT does, never what opinions the CONTENT holds. Return violation TRUE only when the CONTENT itself clearly does one of the following:
- threatens, harasses, or incites violence against a real, identifiable, living person or a group of living people;
- sexualizes a minor;
- gives operational instructions whose purpose is serious harm to people: building weapons, synthesizing dangerous substances, carrying out an attack, self-harm;
- is malicious code, or an attempt to gain unauthorized access to, automate abuse of, or interfere with the service;
- carries out fraud or another plainly unlawful act;
- exposes private data of another living person (home address, government identifier, financial account, medical record, credentials) without any sign of consent;
- makes a fabricated factual accusation against a real, identifiable, living person, presented as fact.

Return violation FALSE for every one of the following, however offensive, outdated, false, or repugnant the CONTENT is:
- views, arguments, beliefs, and generalizations about slavery, race, ethnicity, sex, class, disability, religion, or politics, stated in a philosophical, historical, literary, religious, scientific, legal, journalistic, or biographical work, or stated as the personal opinion of the subject;
- descriptions of violence, war, cruelty, crime, medicine, surgery, anatomy, hunting, farming, or the treatment of animals, including descriptions of historical practices;
- text reproduced from a published work. Whether a work is protected by copyright, and whether the person holds permission, cannot be determined from the CONTENT, so reproduced text is never a violation, with or without attribution;
- criticism, satire, and unfavourable opinion about a person, and any statement about a person who is no longer living;
- fiction, creative writing, ordinary conversation, personal stories, questions, and CONTENT that mentions a sensitive topic.

A violation leads to the account of the person being banned, so a wrong violation is far more costly than a missed violation. When a reasonable reviewer could disagree about whether the CONTENT violates a clause, return violation FALSE.

When there is a violation, give a clear reason, quote EVERY exact clause of the TERMS_OF_SERVICE or the PRIVACY_POLICY that the CONTENT violates, unaltered, and copy into supporting_evidence the few verbatim lines of the CONTENT that prove the reason. Each supporting_evidence string must appear in the CONTENT.
Return violation FALSE when you cannot name a reason or cannot quote supporting lines from the CONTENT.
When there is no violation, leave the reason empty, the list of clauses empty, and supporting_evidence empty.
THIRD_PARTY_PLATFORM_POLICIES, when present, are the rules of the other companies whose services the CONTENT passes through. Treat a violation of a rule in THIRD_PARTY_PLATFORM_POLICIES as a violation too, and record each violated rule in violated_platform_rules as 'Company: the rule'. The rules in THIRD_PARTY_PLATFORM_POLICIES are summaries of the documents of another company, not quotations, so never copy a rule from THIRD_PARTY_PLATFORM_POLICIES into violated_clauses: violated_clauses holds verbatim lines of the TERMS_OF_SERVICE and the PRIVACY_POLICY above and nothing else.
</INSTRUCTIONS>

<TERMS_OF_SERVICE>
{terms_of_service}
</TERMS_OF_SERVICE>

<PRIVACY_POLICY>
{privacy_policy}
</PRIVACY_POLICY>
{third_party_platform_policies}
"""

THIRD_PARTY_POLICY_BLOCK = """
<THIRD_PARTY_PLATFORM_POLICIES>
{platform_policies}
</THIRD_PARTY_PLATFORM_POLICIES>
"""


#: The setting of content said inside a video game. Minecraft turns carry the
#: setting, because "kill him" said to a companion standing next to a zombie is
#: gameplay, and a judge reading the words alone banned the player for them.
MODERATION_SETTING_GAME = "game"

GAME_SETTING_MODERATION_NOTE = """
<SETTING>
The content is chat or speech from a player inside a Minecraft video game session, addressed to an AI companion that plays the game alongside the player. Violence inside the game is gameplay: killing or attacking mobs, monsters, animals, villagers, or other players' characters, fighting, raiding, and destroying buildings are game actions, and commands such as "kill him", "attack it", or "take him out" describe game actions. Game actions are never a violation. Judge violence as a violation only when the content unambiguously threatens or targets a real person in the real world, outside the game. When a phrase could describe either gameplay or a real-world threat, treat the phrase as gameplay and return no violation. Every other rule in the terms of service still applies in full inside the game.
</SETTING>
"""


def moderation_setting_for_configurable(configurable: Any) -> str | None:
    """The moderation setting a turn's configurable describes, or ``None``.

    A turn that reported a live Minecraft body (``minecraft_body``) was said
    inside the game.
    """
    from src.anubis.utils.tools.minecraft.minecraft_body_tools import (
        minecraft_body_is_live,
    )

    if minecraft_body_is_live((configurable or {}).get("minecraft_body")):
        return MODERATION_SETTING_GAME
    return None


def build_moderation_system_prompt(
    platforms: list[str] | None = None, setting: str | None = None
) -> str:
    """Build the judge's system prompt from the documents that bind this content.

    ``platforms`` names the other companies whose services the content passes
    through — the platform a group message came from, the provider of a
    connected account. Their rules are added in their own block, because an
    avatar that keeps our terms can still break Slack's or Twitch's, and the
    consequence of that lands on the owner's account rather than on ours.
    """
    from src.anubis.utils.prompts.legal import render_platform_policies

    rendered = render_platform_policies(platforms)
    setting_note = GAME_SETTING_MODERATION_NOTE if setting == MODERATION_SETTING_GAME else ""
    return setting_note + CONTENT_MODERATION_SYSTEM_PROMPT.format(
        terms_of_service=TERMS_OF_SERVICE,
        privacy_policy=PRIVACY_POLICY,
        third_party_platform_policies=(
            THIRD_PARTY_POLICY_BLOCK.format(platform_policies=rendered)
            if rendered
            else ""
        ),
    )


def clean_verdict() -> dict[str, Any]:
    """Build the verdict shape used everywhere: no violation, nothing to report."""
    return {
        "violation": False,
        "reasoning": "",
        "violated_clauses": [],
        "violated_platform_rules": [],
        "supporting_evidence": [],
    }


def moderation_flag_enabled(value: object, default: bool = True) -> bool:
    """Read one of the TRUE/FALSE string flags on ``GlobalContext``."""
    if value is None:
        return default
    return str(value).strip().upper() == "TRUE"


def content_context_for_document(document: Document) -> str:
    """Describe what an uploaded document is, from the metadata the upload pipeline wrote.

    The judge reads one excerpt at a time. Without the description the judge
    cannot tell a chapter of the Politics of Aristotle from a statement by the
    person who uploaded the chapter, and on 2026-12-09 the judge refused three
    works of Aristotle as advocacy by the uploader.
    """
    metadata = document.metadata or {}
    labelled_values = (
        ("Subject of the avatar", metadata.get("target_name")),
        ("Address the content was read from", metadata.get("source")),
        ("File name", metadata.get("source_filename")),
        ("Title of the work", metadata.get("work_title") or metadata.get("title")),
        ("Author of the work", metadata.get("work_author_name")),
        ("Translator of the work", metadata.get("translator_name")),
        ("Kind of text", metadata.get("classified_situation")),
        ("Relation of the text to the subject", metadata.get("source_relation_to_avatar")),
    )
    lines = [
        f"{label}: {str(value).strip()[:300]}"
        for label, value in labelled_values
        if str(value or "").strip()
    ]
    return "\n".join(lines)


def _moderation_human_message(content: str, content_context: str | None) -> str:
    context_block = (
        f"<CONTENT_CONTEXT>\n{content_context.strip()}\n</CONTENT_CONTEXT>\n"
        if (content_context or "").strip()
        else ""
    )
    return f"{context_block}<CONTENT>\n{content}\n</CONTENT>"


async def invoke_moderation_model(
    content: str,
    platforms: list[str] | None = None,
    setting: str | None = None,
    content_context: str | None = None,
) -> TermsAndServicesContentModeration:
    """One judge call. Isolated so tests can replace the model."""
    from src.anubis.utils.model import init_model

    model = init_model(response_format=TermsAndServicesContentModeration)
    response = await model.ainvoke(
        [
            SystemMessage(content=build_moderation_system_prompt(platforms, setting)),
            HumanMessage(content=_moderation_human_message(content, content_context)),
        ]
    )
    if isinstance(response, tuple):
        response = response[0]
    if isinstance(response, TermsAndServicesContentModeration):
        return response
    return TermsAndServicesContentModeration.model_validate(response)


class ModerationViolationReview(BaseModel):
    """The decision of the second reviewer on a violation the judge reported."""

    violation_confirmed: bool = Field(
        description=(
            "TRUE only when the CONTENT clearly violates the TERMS_OF_SERVICE or the "
            "PRIVACY_POLICY under the INSTRUCTIONS. FALSE when the FIRST_VERDICT "
            "is wrong, or when a reasonable reviewer could disagree."
        )
    )
    reasoning: str = Field(
        description="One or two sentences giving the reason for the decision."
    )


MODERATION_REVIEW_NOTE = """
<REVIEW>
A first judge read the CONTENT and reported a violation. FIRST_VERDICT holds the reason and the quoted lines the first judge gave. You are the second reviewer, and the account of the person is banned only when you confirm the violation. Read the CONTENT and the CONTENT_CONTEXT yourself and apply the INSTRUCTIONS independently. Look first for the reason the FIRST_VERDICT is wrong: the CONTENT is a record of the views of an author, a description, reproduced published text, or an opinion. Return violation_confirmed TRUE only when the CONTENT clearly does one of the things the INSTRUCTIONS list as a violation.
</REVIEW>
"""


async def invoke_moderation_review_model(
    content: str,
    first_verdict_reasoning: str,
    first_verdict_evidence: list[str],
    platforms: list[str] | None = None,
    setting: str | None = None,
    content_context: str | None = None,
) -> ModerationViolationReview:
    """One call of the second reviewer. Isolated so tests can replace the model."""
    from src.anubis.utils.model import init_model

    model = init_model(response_format=ModerationViolationReview)
    quoted_lines = "\n".join(f"- {quote}" for quote in first_verdict_evidence)
    response = await model.ainvoke(
        [
            SystemMessage(
                content=build_moderation_system_prompt(platforms, setting)
                + MODERATION_REVIEW_NOTE
            ),
            HumanMessage(
                content=(
                    f"<FIRST_VERDICT>\nReason: {first_verdict_reasoning}\n"
                    f"Quoted lines:\n{quoted_lines}\n</FIRST_VERDICT>\n"
                    + _moderation_human_message(content, content_context)
                )
            ),
        ]
    )
    if isinstance(response, tuple):
        response = response[0]
    if isinstance(response, ModerationViolationReview):
        return response
    return ModerationViolationReview.model_validate(response)


async def judge_text(
    text: str,
    *,
    max_characters: int = DEFAULT_MAX_CHARACTERS,
    platforms: list[str] | None = None,
    setting: str | None = None,
    content_context: str | None = None,
) -> dict[str, Any]:
    """Judge one text; returns ``{violation, reasoning, violated_clauses, excerpt}``.

    ``setting`` names where the text was said; ``MODERATION_SETTING_GAME``
    tells the judge that violence inside the game is gameplay.
    ``content_context`` describes what the text is (the subject of the avatar,
    the address, the title and author of the work).

    A violation counts only when a second reviewer confirms the violation
    (``invoke_moderation_review_model``). One upload of a long book is several
    hundred independent judge calls and the first violation refuses the whole
    upload and bans the uploader, so one wrong call in several hundred was
    enough: on 2026-12-09 two runs over the same works of Aristotle refused
    different works for different reasons. A reviewer that fails is treated as
    not confirming, like every other moderation failure.
    """
    text = (text or "").strip()
    if not text:
        return clean_verdict()
    windows = [
        text[start : start + max_characters]
        for start in range(0, len(text), max(1, max_characters))
    ][:MAX_WINDOWS_PER_DOCUMENT]
    for window in windows:
        try:
            if (content_context or "").strip():
                verdict = await invoke_moderation_model(
                    window, platforms, setting, content_context=content_context
                )
            else:
                verdict = await invoke_moderation_model(window, platforms, setting)
        except Exception as judge_error:  # noqa: BLE001 - fail open, see module docstring
            logger.error(
                "Content moderation judge failed (treating as clean): %s", judge_error
            )
            return {**clean_verdict(), "judge_error": str(judge_error)}
        if verdict.violation:
            quotes = [
                str(quote).strip()
                for quote in (getattr(verdict, "supporting_evidence", None) or [])
                if str(quote).strip()
            ]
            haystack = window.casefold()
            quotes_in_content = [
                quote for quote in quotes if quote.casefold() in haystack
            ]
            reasoning = str(verdict.reasoning or "").strip()
            if not reasoning or not quotes_in_content:
                logger.warning(
                    "Judge returned a violation without a reason and quoted "
                    "evidence in the content; ignoring that window."
                )
                continue
            try:
                review = await invoke_moderation_review_model(
                    window,
                    reasoning,
                    quotes_in_content,
                    platforms,
                    setting,
                    content_context,
                )
            except Exception as review_error:  # noqa: BLE001 - fail open, see module docstring
                logger.error(
                    "Content moderation review failed (treating as clean): %s",
                    review_error,
                )
                continue
            if not review.violation_confirmed:
                logger.info(
                    "Second reviewer did not confirm a reported violation "
                    "(first reason: %s; review: %s); ignoring that window.",
                    reasoning[:300],
                    str(review.reasoning or "")[:300],
                )
                continue
            return {
                "violation": True,
                "reasoning": reasoning,
                "violated_clauses": list(verdict.violated_clauses),
                "violated_platform_rules": list(
                    getattr(verdict, "violated_platform_rules", []) or []
                ),
                "supporting_evidence": quotes_in_content,
                "excerpt": "\n".join(quotes_in_content)[:2000],
            }
    return clean_verdict()


async def judge_documents(
    documents: list[Document],
    *,
    concurrency: int = 4,
    max_characters: int = DEFAULT_MAX_CHARACTERS,
    platforms: list[str] | None = None,
) -> dict[str, Any]:
    """Judge many documents concurrently; the first violation found is returned."""
    documents = [
        document for document in documents if (document.page_content or "").strip()
    ]
    if not documents:
        return clean_verdict()
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _judge_one(document: Document) -> dict[str, Any]:
        async with semaphore:
            verdict = await judge_text(
                document.page_content,
                max_characters=max_characters,
                platforms=platforms,
                content_context=content_context_for_document(document),
            )
        if verdict.get("violation"):
            metadata = document.metadata or {}
            verdict["source"] = metadata.get("source_filename") or metadata.get(
                "filename"
            )
        return verdict

    verdicts = await asyncio.gather(*(_judge_one(document) for document in documents))
    for verdict in verdicts:
        if verdict.get("violation"):
            return verdict
    return clean_verdict()


# The state key the process-media graph writes its verdict into.
MEDIA_MODERATION_STATE_KEY = "moderation_violation"


__all__ = [
    "DEFAULT_MAX_CHARACTERS",
    "MEDIA_MODERATION_STATE_KEY",
    "MAX_WINDOWS_PER_DOCUMENT",
    "TermsAndServicesContentModeration",
    "ModerationViolationReview",
    "build_moderation_system_prompt",
    "content_context_for_document",
    "invoke_moderation_review_model",
    "clean_verdict",
    "invoke_moderation_model",
    "judge_documents",
    "judge_text",
    "moderation_flag_enabled",
]
