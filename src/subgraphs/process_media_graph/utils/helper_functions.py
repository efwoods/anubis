import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import NAMESPACE_URL, uuid4, uuid5

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.store.base import BaseStore

from src.anubis.utils.classes.ContentSituationClassificationClass import (
    ContentSituationClassificationClass,
)
from src.anubis.utils.classes.FactRewriterClass import FactRewriterClass
from src.anubis.utils.classes.FirstPersonRewriterClass import (
    FirstPersonRewriterClass,
)
from src.anubis.utils.classes.ReferenceDocumentClassificationClass import (
    ReferenceDocumentClassificationClass,
)
from src.anubis.utils.tokenizer import count_tokens

logger = logging.getLogger(__name__)


CLASSIFICATION_INPUT_CHAR_LIMIT = 5000

REFERENCE_MEDIA_CLASSIFICATION_REASONING = (
    "Uploaded as reference media: consulted as knowledge, "
    "not used to reconstruct identity."
)


def reference_media_classification_metadata() -> dict:
    """Metadata stamped on every Document produced from an explicit
    ``reference_media`` upload (a menu or other consultable material)."""
    return {
        "classified_situation": "proprietary_content",
        "is_menu_or_religious_text": True,
        "is_reference_media": True,
        "reference_media": True,
        "classification_reasoning": REFERENCE_MEDIA_CLASSIFICATION_REASONING,
    }


async def store_explicit_reference_media_documents(
    *,
    media_item: Dict[str, Any],
    user_id: str,
    assistant_id: str,
    namespace_filename: str,
) -> List[Document]:
    """Chunk text into the ``document`` namespace without identity analysis.

    Used when the caller marked the upload ``reference_media``: a restaurant
    menu, a price list, or other consultable material. The chunks are
    vectorstore-acceptable so the avatar can retrieve them, and they are
    never adapter-acceptable or analysis-acceptable.
    """
    documents = await process_text_media_item_target_for_vectorstore(
        media_item=media_item,
        user_id=user_id,
        assistant_id=assistant_id,
        classification_metadata=reference_media_classification_metadata(),
        use_semantic_chunks=False,
        namespace="document",
    )
    for document in documents:
        document.metadata.update(
            {
                "vectorstore_acceptable": True,
                "adapter_acceptable": False,
                "analysis_acceptable": False,
                "namespace_filename": namespace_filename,
                "reference_media": True,
                "is_reference_media": True,
            }
        )
    return documents


def _coerce_classification_input_to_string(content: Any) -> str:
    """Normalize any text/json content to a string for classifier input."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, bytes):
        try:
            return content.decode("utf-8", errors="replace")
        except Exception:
            return ""
    try:
        return json.dumps(content, ensure_ascii=False, default=str)
    except Exception:
        return str(content)


def _classification_slice(
    text: str, limit: int = CLASSIFICATION_INPUT_CHAR_LIMIT
) -> str:
    return text[:limit] if len(text) > limit else text


def normal_chunking(
    text_content: str, metadata: dict, chunk_size: int = 1024, chunk_overlap: int = 150
):
    """Token-aware recursive chunking for downstream Document creation."""
    separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=count_tokens,
        is_separator_regex=False,
    )

    if isinstance(text_content, list):
        texts = text_content
    else:
        texts = [text_content]

    texts = list(set([text.strip() for text in texts if text.strip()]))

    docs = text_splitter.create_documents(texts=texts, metadatas=[metadata])
    return docs


async def split_text_into_chunks(
    text_splitter: RecursiveCharacterTextSplitter,
    text_content: str,
    source_metadata: dict,
    source: str,
    user_id: str,
    assistant_id: str,
    classification_metadata: dict,
    idx: int,
    document_id: str,
    filename: str,
    filename_uuid5: str,
):
    """Helper for chunking when an external splitter is supplied."""

    text_chunks = text_splitter.split_text(text_content)
    documents: List[Document] = []
    current_timestamp = datetime.now(tz=timezone.utc).isoformat()

    for chunk in text_chunks:
        doc = Document(
            page_content=chunk,
            metadata={
                "user_id": user_id,
                "assistant_id": assistant_id,
                "created_at": current_timestamp,
                "processing_task_id": str(uuid4()),
                "source": source,
                "type": "text",
                "chunk_index": idx,
                "total_chunks": len(text_chunks),
                "filename": filename,
                "filename_uuid5": str(uuid5(NAMESPACE_URL, filename)),
                "document_id": str(uuid4()),
            },
        )
        idx += 1
        doc.metadata.update(source_metadata)
        if classification_metadata is not None:
            doc.metadata.update(classification_metadata)
        documents.append(doc)

    return idx, documents


async def process_text_media_item_target_for_vectorstore(
    media_item: Dict[str, Any],
    user_id: str,
    assistant_id: str,
    chunk_size: int = 1024,
    chunk_overlap: int = 150,
    classification_metadata: Optional[dict] = None,
    use_semantic_chunks: bool = False,
    namespace: str = "document",
) -> List[Document]:
    """Chunk text/string content into Documents tagged with the desired namespace.

    The ``namespace`` arg sets ``metadata['namespace']`` on every produced chunk so the
    indexer can place it under ``(user_id, assistant_id, namespace, filename)``.
    """

    logger.info("process_text_media_item_target_for_vectorstore entrypoint")
    try:
        text_content = _coerce_classification_input_to_string(
            media_item.get("content", "")
        )
        filename = media_item.get("metadata", {}).get("filename", "")
        filename_uuid5 = str(uuid5(NAMESPACE_URL, filename or "unknown"))

        source_metadata = media_item.get("metadata", {}) or {}
        source = source_metadata.get("source", "user_upload")

        if not text_content.strip():
            logger.warning("Empty text content in media_item")
            return []

        _ = use_semantic_chunks
        all_documents = normal_chunking(
            text_content=text_content,
            metadata={},
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        current_timestamp = datetime.now(tz=timezone.utc).isoformat()
        total_chunks = len(all_documents)
        idx = 0

        for document in all_documents:
            document.metadata.update(
                {
                    "user_id": user_id,
                    "assistant_id": assistant_id,
                    "created_at": current_timestamp,
                    "processing_task_id": str(uuid4()),
                    "source": source,
                    "type": "text",
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "filename": filename,
                    "filename_uuid5": filename_uuid5,
                    "document_id": str(uuid4()),
                    "namespace": namespace,
                }
            )
            document.metadata.update(source_metadata)
            if classification_metadata is not None:
                document.metadata.update(classification_metadata)
            idx += 1

        for document in all_documents:
            document.metadata.update({"total_chunks": idx})

        return all_documents

    except Exception as e:
        logger.exception(
            "Error in text chunking during process media item target for vector store: %s",
            e,
        )
        raise


def _is_quotes_per_line_text(text: str) -> bool:
    """Detect a file whose non-empty lines are each a complete standalone quote.

    Heuristic (any one fails -> not quotes-per-line):
        * >= 2 non-empty lines.
        * No line is a continuation: lines do not start with whitespace.
        * At least 70% of non-empty lines either fit a tweet (<= 280 chars stripped)
          OR end with sentence-terminating punctuation (. ? ! " ' ) ]).
    """
    raw_lines = text.splitlines()
    non_empty = [l for l in raw_lines if l.strip()]
    if len(non_empty) < 2:
        return False
    if any(l.startswith((" ", "\t")) for l in non_empty):
        return False
    terminators = (".", "?", "!", '"', "\u201d", "'", "\u2019", ")", "]")
    discrete = 0
    for line in non_empty:
        s = line.strip()
        if len(s) <= 280 or s.endswith(terminators):
            discrete += 1
    return (discrete / len(non_empty)) >= 0.7


def _build_quote_documents_per_line(
    text_content: str,
    user_id: str,
    assistant_id: str,
    media_item: Dict[str, Any],
    classification_metadata: Dict[str, Any],
) -> List[Document]:
    """One Document per non-empty line under the ``quote`` namespace."""
    lines = text_content.splitlines()

    # Unique non-empty lines
    lines = list(set([line for line in lines if line.strip()]))
    filename = media_item.get("metadata", {}).get("filename", "")
    filename_uuid5 = str(uuid5(NAMESPACE_URL, filename or "unknown"))
    source_metadata = media_item.get("metadata", {}) or {}
    source = source_metadata.get("source", "user_upload")

    documents: List[Document] = []
    idx = 0
    current_timestamp = datetime.now(tz=timezone.utc).isoformat()

    for line in lines:
        doc = Document(
            page_content=line,
            metadata={
                "user_id": user_id,
                "assistant_id": assistant_id,
                "created_at": current_timestamp,
                "processing_task_id": str(uuid4()),
                "source": source,
                "type": "text",
                "chunk_index": idx,
                "filename": filename,
                "filename_uuid5": filename_uuid5,
                "document_id": str(uuid4()),
                "namespace": "quote",
                "vectorstore_acceptable": True,
                "adapter_acceptable": True,
                "synthetic": False,
            },
        )
        doc.metadata.update(source_metadata)
        if classification_metadata:
            doc.metadata.update(classification_metadata)
        documents.append(doc)
        idx += 1

    for d in documents:
        d.metadata.update({"total_chunks": idx})

    return documents


async def _build_identity_documents_from_facts(
    facts: List[dict],
    *,
    user_id: str,
    assistant_id: str,
    media_item: Dict[str, Any],
    original_statement: str = "",
    concise_context_summary: str = "",
    target_name: Optional[str] = None,
) -> List[Document]:
    """Run FirstPersonRewriter over rewritten facts and emit identity Documents.

    Each output Document is one first-person identity statement with full
    provenance preserved in metadata: original_statement (the verbatim
    source text the fact rewriter saw — appended in code by
    :class:`FactRewriterClass`), rewritten_statement (lawsuit-safer
    third-person phrasing produced by the model), first_person_statement
    (final identity content produced by :class:`FirstPersonRewriterClass`),
    source (filename or URL the fact came from), target_name (caller hint
    appended in code), and ``synthetic=True`` because an LLM produced the
    wording.

    The identity-namespace embed field (``document.kwargs.page_content``) is
    the first-person statement, so retrieval at chat time finds these as
    primary self-knowledge of the avatar.

    Each Document is both ``vectorstore_acceptable`` (stored under ``identity``)
    and ``analysis_acceptable`` (queued for the analyzer fan-out), so a
    biographical fact is preserved verbatim as self-knowledge while also driving
    the latent-feature/OCEAN/emotional-trigger analysis — storage and analysis
    are maintained side by side rather than being mutually exclusive.
    """
    if not facts:
        return []

    rewritten_inputs: List[str] = [
        (f.get("rewritten_statement") or "").strip() for f in facts
    ]
    rewriter = FirstPersonRewriterClass()
    # ``target_name`` must reach the rewriter, not just the metadata below.
    # The fact extractor upstream deliberately harvests statements made ABOUT
    # the target by other speakers, so a rewriter that does not know who the
    # target is converts a colleague's "I have worked with <target> for years"
    # into the target's own first-person fact, and the avatar ends up
    # describing itself as its own colleague.
    rewriter_response = await rewriter.rewrite(
        rewritten_inputs,
        concise_context_summary=concise_context_summary,
        target_name=target_name,
    )
    statements = rewriter_response.get("statements") or []

    item_metadata = media_item.get("metadata", {}) or {}
    filename = item_metadata.get("filename", "")
    filename_uuid5 = str(uuid5(NAMESPACE_URL, filename or "unknown"))
    source = item_metadata.get("source") or filename or "user_upload"
    current_timestamp = datetime.now(tz=timezone.utc).isoformat()

    documents: List[Document] = []
    for idx, fact in enumerate(facts):
        if idx >= len(statements):
            break
        stmt = statements[idx] or {}
        first_person = (stmt.get("first_person_statement") or "").strip()
        if first_person != "":
            first_person = (
                "<FACT_CONTEXT_AND_FACT>"
                + " <FACT_CONTEXT>"
                + (concise_context_summary.strip())
                + "</FACT_CONTEXT>"
                + "<FACT>"
                + first_person
                + "</FACT>"
                + "</FACT_CONTEXT_AND_FACT>"
            )

        if not first_person:
            continue
        doc = Document(
            page_content=first_person,
            metadata={
                "user_id": user_id,
                "assistant_id": assistant_id,
                "created_at": current_timestamp,
                "processing_task_id": str(uuid4()),
                "source": source,
                "type": "text",
                "filename": filename,
                "filename_uuid5": filename_uuid5,
                "document_id": str(uuid4()),
                "namespace": "identity",
                "vectorstore_acceptable": True,
                "adapter_acceptable": False,
                # Biographical facts are stored under ``identity`` AND fed to the
                # analysis pipeline: the first-person fact is exactly the input
                # the latent-feature/OCEAN/emotional-trigger analyzers consume to
                # derive beliefs, values, history, relationships, etc. Storage and
                # analysis are maintained side by side (the doc lands on both the
                # vectorstore-index buffer and the analysis queue; analyzer
                # outputs are separate ``analysis``-namespace Documents).
                "analysis_acceptable": True,
                "classified_situation": "biographical_facts",
                "synthetic": True,
                "original_statement": original_statement,
                "rewritten_statement": fact.get("rewritten_statement", ""),
                "concise_context_summary": concise_context_summary,
                "target_name": target_name,
            },
        )
        documents.append(doc)
    return documents


async def _build_biographical_identity_documents(
    text_content: str,
    *,
    user_id: str,
    assistant_id: str,
    media_item: Dict[str, Any],
    target_name: Optional[str] = None,
) -> List[Document]:
    """Run FactRewriter then FirstPersonRewriter and emit identity Documents."""
    extractor = FactRewriterClass()
    fact_response = await extractor.extract(
        input_str=_classification_slice(text_content),
        target_name=target_name,
    )
    facts = fact_response.get("facts") or []
    return await _build_identity_documents_from_facts(
        facts,
        user_id=user_id,
        assistant_id=assistant_id,
        media_item=media_item,
        original_statement=fact_response.get("original_statement", ""),
        target_name=fact_response.get("target_name") or target_name,
        concise_context_summary=fact_response.get("concise_context_summary", ""),
    )


def coalesce_segments_by_speaker(
    segments: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge consecutive same-speaker segments into single alternating turns.

    Walks ``segments`` in order; while the next segment shares the current
    turn's ``speaker`` label its ``text`` is concatenated into the current
    turn, ``end`` is extended to the later segment's end, and ``is_target`` is
    OR-ed. A change of speaker label closes the current turn and opens a new
    one. The result is an alternating-speaker list of turns, each carrying
    ``speaker``, ``text``, ``start``, ``end`` and ``is_target``.

    Idempotent: re-running over an already-coalesced list yields an equivalent
    list, so callers may safely coalesce defensively.
    """
    turns: List[Dict[str, Any]] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        speaker = str(seg.get("speaker") or "unknown")
        if turns and turns[-1]["speaker"] == speaker:
            prev = turns[-1]
            prev["text"] = f"{prev['text']} {text}".strip()
            prev["end"] = seg.get("end", prev.get("end"))
            prev["is_target"] = bool(prev.get("is_target")) or bool(
                seg.get("is_target")
            )
        else:
            new_turn = {
                "speaker": speaker,
                "text": text,
                "start": seg.get("start"),
                "end": seg.get("end"),
                "is_target": bool(seg.get("is_target")),
            }
            # Carry the opening segment's chunk index onto the turn when present
            # (consecutive same-label segments are always from the same chunk
            # after per-chunk label namespacing). Absent for text-sourced
            # segments, which never set chunk_idx.
            if seg.get("chunk_idx") is not None:
                new_turn["chunk_idx"] = seg.get("chunk_idx")
            turns.append(new_turn)
    return turns


DEFAULT_DIARIZATION_FRAGMENT_MAXIMUM_SECONDS = 1.0
DEFAULT_DIARIZATION_FRAGMENT_MAXIMUM_GAP_SECONDS = 0.5


def _segment_time_bounds(segment: Dict[str, Any]) -> Optional[tuple[float, float]]:
    """Return ``(start, end)`` in seconds, or ``None`` when either bound is missing."""
    try:
        return float(segment.get("start")), float(segment.get("end"))
    except (TypeError, ValueError):
        return None


def merge_interleaved_fragments(
    segments: List[Dict[str, Any]],
    *,
    fragment_maximum_seconds: float = DEFAULT_DIARIZATION_FRAGMENT_MAXIMUM_SECONDS,
    maximum_gap_seconds: float = DEFAULT_DIARIZATION_FRAGMENT_MAXIMUM_GAP_SECONDS,
) -> List[Dict[str, Any]]:
    """Regroup overlapping speech so each speaker's sentence stays in one piece.

    When two people talk over each other, a diarizer cuts both sentences into
    sub-second pieces and emits the pieces alternately ("see that moon in" /
    "I" / "the bottom of" / "can keep" / "it that's" / "this?").
    ``coalesce_segments_by_speaker`` merges only consecutive same-speaker
    segments, so every piece became a separate turn and a separate one-word
    quote document.

    A fragment run is a maximal sequence of consecutive segments, each shorter
    than ``fragment_maximum_seconds``, separated by at most
    ``maximum_gap_seconds``, and spoken by two or more speakers. Inside a
    fragment run the segments are regrouped per speaker, keeping each speaker's
    word order. The speaker of the segment before the fragment run is emitted
    first and the speaker of the segment after the fragment run is emitted last,
    so ``coalesce_segments_by_speaker`` then joins each regrouped sentence to
    the surrounding turn of the same speaker.

    Segments outside a fragment run, and segments with no usable timestamps,
    are returned unchanged and in the original order. The function is pure and
    never drops text.
    """
    usable_segments = [
        segment
        for segment in segments
        if isinstance(segment, dict) and (segment.get("text") or "").strip()
    ]

    def _is_fragment(segment: Dict[str, Any]) -> bool:
        bounds = _segment_time_bounds(segment)
        if bounds is None:
            return False
        return (bounds[1] - bounds[0]) < fragment_maximum_seconds

    def _speaker_of(segment: Dict[str, Any]) -> str:
        return str(segment.get("speaker") or "unknown")

    merged_segments: List[Dict[str, Any]] = []
    index = 0
    while index < len(usable_segments):
        segment = usable_segments[index]
        if not _is_fragment(segment):
            merged_segments.append(segment)
            index += 1
            continue

        run_end = index + 1
        while run_end < len(usable_segments) and _is_fragment(usable_segments[run_end]):
            previous_bounds = _segment_time_bounds(usable_segments[run_end - 1])
            next_bounds = _segment_time_bounds(usable_segments[run_end])
            if (next_bounds[0] - previous_bounds[1]) > maximum_gap_seconds:
                break
            run_end += 1
        fragment_run = usable_segments[index:run_end]

        speakers_in_order: List[str] = []
        for fragment in fragment_run:
            if _speaker_of(fragment) not in speakers_in_order:
                speakers_in_order.append(_speaker_of(fragment))
        if len(speakers_in_order) < 2:
            merged_segments.extend(fragment_run)
            index = run_end
            continue

        speaker_before_run = (
            _speaker_of(merged_segments[-1]) if merged_segments else None
        )
        speaker_after_run = (
            _speaker_of(usable_segments[run_end])
            if run_end < len(usable_segments)
            else None
        )
        emission_order = list(speakers_in_order)
        if speaker_before_run in emission_order:
            emission_order.remove(speaker_before_run)
            emission_order.insert(0, speaker_before_run)
        if (
            speaker_after_run in emission_order
            and speaker_after_run != speaker_before_run
        ):
            emission_order.remove(speaker_after_run)
            emission_order.append(speaker_after_run)

        for speaker in emission_order:
            speaker_fragments = [
                fragment for fragment in fragment_run if _speaker_of(fragment) == speaker
            ]
            regrouped_segment = dict(speaker_fragments[0])
            regrouped_segment["text"] = " ".join(
                (fragment.get("text") or "").strip() for fragment in speaker_fragments
            )
            regrouped_segment["start"] = min(
                _segment_time_bounds(fragment)[0] for fragment in speaker_fragments
            )
            regrouped_segment["end"] = max(
                _segment_time_bounds(fragment)[1] for fragment in speaker_fragments
            )
            regrouped_segment["is_target"] = any(
                bool(fragment.get("is_target")) for fragment in speaker_fragments
            )
            merged_segments.append(regrouped_segment)
        index = run_end
    return merged_segments


def _build_target_quote_documents_from_dialogue(
    dialogue_segments: List[Dict[str, Any]],
    *,
    user_id: str,
    assistant_id: str,
    media_item: Dict[str, Any],
    target_name: Optional[str],
) -> List[Document]:
    """One Document per target turn in a diarized dialogue (verbatim).

    Target turns are pre-tagged ``classified_situation="tweets_or_quotes"`` and
    are NOT re-run through the content classifier. Each carries an
    ``adapter_prompt`` metadata field holding the text of the immediately
    preceding non-target turn (the "prerequisite/prompting" statement) when one
    exists, else ``None`` so the adapter builder falls back to a synthetic
    prompt. ``dialogue_segments`` must be the FULL ordered turn list (not just
    the target turns) so the predecessor can be resolved.
    """
    item_metadata = media_item.get("metadata", {}) or {}
    filename = item_metadata.get("filename", "")
    filename_uuid5 = str(uuid5(NAMESPACE_URL, filename or "unknown"))
    source = item_metadata.get("source") or filename or "user_upload"
    current_timestamp = datetime.now(tz=timezone.utc).isoformat()

    target_indices = [
        i
        for i, seg in enumerate(dialogue_segments)
        if seg.get("is_target") and (seg.get("text") or "").strip()
    ]
    total = len(target_indices)

    documents: List[Document] = []
    for chunk_idx, seg_idx in enumerate(target_indices):
        seg = dialogue_segments[seg_idx]
        text = (seg.get("text") or "").strip()
        adapter_prompt: Optional[str] = None
        if seg_idx > 0:
            prev = dialogue_segments[seg_idx - 1]
            if not prev.get("is_target"):
                adapter_prompt = (prev.get("text") or "").strip() or None
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "user_id": user_id,
                    "assistant_id": assistant_id,
                    "created_at": current_timestamp,
                    "processing_task_id": str(uuid4()),
                    "source": source,
                    "type": "text",
                    "chunk_index": chunk_idx,
                    "total_chunks": total,
                    "filename": filename,
                    "filename_uuid5": filename_uuid5,
                    "document_id": str(uuid4()),
                    "namespace": "quote",
                    "vectorstore_acceptable": True,
                    "adapter_acceptable": True,
                    "adapter_formatted": False,
                    "analysis_acceptable": True,
                    "classified_situation": "tweets_or_quotes",
                    "synthetic": False,
                    "speaker": seg.get("speaker"),
                    "is_target": True,
                    "target_name": target_name,
                    "adapter_prompt": adapter_prompt,
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                },
            )
        )
    return documents


def build_all_speakers_quote_documents(
    statements: List[Dict[str, Any]],
    *,
    user_id: str,
    assistant_id: str,
    media_item: Dict[str, Any],
    target_name: Optional[str],
    multi_speaker: bool,
) -> List[Document]:
    """One verbatim ``quote`` Document per statement when EVERY speaker is the
    avatar (the ``create_reference_media_from_playlist`` path only).

    This is a standalone builder: it never calls — and is never called by — the
    standard dialogue/quote/monologue helpers, so it cannot change any behaviour
    of the normal media-processing pipeline.

    Each statement (a diarized turn) becomes one adapter-eligible ``quote``
    Document. The synthesized question is decided per statement by
    :func:`process_adapter_documents` from the ``adapter_prompt`` metadata:

    * ``multi_speaker=True`` (a dialogue): the immediately preceding statement's
      text is attached as ``adapter_prompt`` so the real prior turn is **reused**
      as the question (the first statement has no predecessor → ``None`` →
      synthesized).
    * ``multi_speaker=False`` (one speaker): no ``adapter_prompt`` is attached,
      so a question is **generated** for every statement.
    """
    item_metadata = media_item.get("metadata", {}) or {}
    filename = item_metadata.get("filename", "")
    filename_uuid5 = str(uuid5(NAMESPACE_URL, filename or "unknown"))
    source = item_metadata.get("source") or filename or "user_upload"
    current_timestamp = datetime.now(tz=timezone.utc).isoformat()

    valid = [s for s in statements if (s.get("text") or "").strip()]
    total = len(valid)

    documents: List[Document] = []
    for idx, seg in enumerate(valid):
        text = (seg.get("text") or "").strip()
        adapter_prompt: Optional[str] = None
        if multi_speaker and idx > 0:
            adapter_prompt = (valid[idx - 1].get("text") or "").strip() or None
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "user_id": user_id,
                    "assistant_id": assistant_id,
                    "created_at": current_timestamp,
                    "processing_task_id": str(uuid4()),
                    "source": source,
                    "type": "text",
                    "chunk_index": idx,
                    "total_chunks": total,
                    "filename": filename,
                    "filename_uuid5": filename_uuid5,
                    "document_id": str(uuid4()),
                    "namespace": "quote",
                    "vectorstore_acceptable": True,
                    "adapter_acceptable": True,
                    "adapter_formatted": False,
                    "analysis_acceptable": True,
                    "classified_situation": (
                        "dialogue" if multi_speaker else "monologue"
                    ),
                    "synthetic": False,
                    "speaker": seg.get("speaker"),
                    "is_target": True,
                    "target_name": target_name,
                    "adapter_prompt": adapter_prompt,
                    "create_reference_media_from_playlist": True,
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                },
            )
        )
    return documents


def _build_adapter_dialogue_document(
    dialogue_segments: List[Dict[str, Any]],
    *,
    user_id: str,
    assistant_id: str,
    media_item: Dict[str, Any],
    target_name: Optional[str],
) -> Optional[Document]:
    """One adapter-namespace Document holding the role-converted conversation."""
    if not dialogue_segments:
        return None

    role_messages: List[Dict[str, str]] = []
    for seg in dialogue_segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        role = "assistant" if seg.get("is_target") else "user"
        if role_messages and role_messages[-1]["role"] == role:
            role_messages[-1]["content"] = role_messages[-1]["content"] + "\n" + text
        else:
            role_messages.append({"role": role, "content": text})

    if not any(m["role"] == "assistant" for m in role_messages):
        return None

    item_metadata = media_item.get("metadata", {}) or {}
    filename = item_metadata.get("filename", "")
    filename_uuid5 = str(uuid5(NAMESPACE_URL, filename or "unknown"))
    source = item_metadata.get("source") or filename or "user_upload"
    current_timestamp = datetime.now(tz=timezone.utc).isoformat()

    speakers_seen = sorted(
        {seg.get("speaker") for seg in dialogue_segments if seg.get("speaker")}
    )

    return Document(
        page_content=json.dumps({"messages": role_messages}, ensure_ascii=False),
        metadata={
            "user_id": user_id,
            "assistant_id": assistant_id,
            "created_at": current_timestamp,
            "processing_task_id": str(uuid4()),
            "source": source,
            "type": "adapter_conversation",
            "filename": filename,
            "filename_uuid5": filename_uuid5,
            "document_id": str(uuid4()),
            "namespace": "adapter",
            "vectorstore_acceptable": False,
            "adapter_acceptable": True,
            "analysis_acceptable": False,
            "classified_situation": "dialogue",
            "synthetic": False,
            "target_name": target_name,
            "speakers": speakers_seen,
            "messages": role_messages,
        },
    )


def _format_dialogue_transcript(
    segments: List[Dict[str, Any]], *, target_name: Optional[str] = None
) -> str:
    """Render coalesced turns as ``speaker: text`` lines for whole-scene summary.

    The target's turns carry the diarizer's known-speaker label (``avatar``),
    which is not a person's name. When ``target_name`` is given, the target's
    turns are rendered under ``target_name`` so the scene summary names the
    avatar instead of treating "avatar" as a person.
    """
    lines: List[str] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        speaker = str(seg.get("speaker") or "unknown")
        if target_name and seg.get("is_target"):
            speaker = target_name
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


async def generate_scene_summary(
    transcript_text: str, *, target_name: Optional[str] = None
) -> str:
    """Spec Step 1: ONE structured-output summary of the entire scene.

    Reuses the concise-context-summary model (the same model the fact rewriter
    uses) over the FULL transcript so each target statement can later be
    analyzed with the overall situation as situational context. Returns ``""``
    on empty input or any failure, in which case analysis simply proceeds
    without the scene context.
    """
    text = (transcript_text or "").strip()
    if not text:
        return ""
    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        from src.anubis.utils.classes.FactRewriterClass import (
            ConciseContextOfTheSourceOfFacts,
        )
        from src.anubis.utils.model import init_model
        from src.anubis.utils.prompts.concise_context_summary_prompt import (
            CONCISE_CONTEXT_SUMMARY_SYSTEM_PROMPT,
        )

        model = init_model(response_format=ConciseContextOfTheSourceOfFacts)
        response = await model.ainvoke(
            [
                SystemMessage(
                    content=CONCISE_CONTEXT_SUMMARY_SYSTEM_PROMPT.format(
                        target_name=target_name
                    )
                ),
                HumanMessage(content=text),
            ]
        )
        return (getattr(response, "concise_context_summary", "") or "").strip()
    except Exception as exc:
        logger.warning("Scene summary generation failed: %s", exc)
        return ""


async def _attach_target_analysis_context(
    target_quote_docs: List[Document], *, scene_summary: str
) -> None:
    """Spec Step 2 prep: stamp whole-scene summary + guaranteed user-context.

    Each target quote already carries ``adapter_prompt`` (the preceding
    non-target turn) when one exists. This adds, in place:

      * ``scene_summary`` — the one whole-scene summary, identical across every
        target statement in the dialogue.
      * ``user_context`` — the "user" turn the target statement responds to,
        used by the per-target analyzers. When the target led the conversation
        (no preceding non-target turn), a synthetic user statement is generated
        from the target statement so there is ALWAYS a target statement with a
        previous user input (per the spec).
    """
    if not target_quote_docs:
        return

    missing = [
        d
        for d in target_quote_docs
        if not (d.metadata.get("adapter_prompt") or "").strip()
    ]
    synthetic_iter = iter(())
    if missing:
        from src.anubis.utils.dataset.formatting import create_question_list

        synth = await create_question_list([d.page_content or "" for d in missing])
        synthetic_iter = iter(synth)

    for doc in target_quote_docs:
        if scene_summary:
            doc.metadata["scene_summary"] = scene_summary
        real = (doc.metadata.get("adapter_prompt") or "").strip()
        if real:
            doc.metadata["user_context"] = real
        else:
            doc.metadata["user_context"] = next(synthetic_iter, "")
            doc.metadata["user_context_synthetic"] = True


def window_target_speech(
    turns: List[Dict[str, Any]], limit: int = CLASSIFICATION_INPUT_CHAR_LIMIT
) -> List[Dict[str, Any]]:
    """Group consecutive target turns into text windows of at most ``limit`` chars.

    The fact extractor reads at most ``CLASSIFICATION_INPUT_CHAR_LIMIT``
    characters per call (see :func:`_classification_slice`), so a long
    monologue is handed over in order, one window at a time, instead of having
    everything past the first slice silently dropped. A single turn longer
    than ``limit`` becomes its own window and is sliced by the extractor.

    Each window carries the concatenated ``text``, the ``speaker`` label of the
    first turn, and the ``start`` of its first turn and ``end`` of its last.
    Turns that are not the target's, or that carry no text, are skipped.
    """
    windows: List[Dict[str, Any]] = []
    current: Dict[str, Any] | None = None
    for turn in turns:
        if not isinstance(turn, dict) or not turn.get("is_target"):
            continue
        text = (turn.get("text") or "").strip()
        if not text:
            continue
        if current is not None and len(current["text"]) + 1 + len(text) <= limit:
            current["text"] = f"{current['text']} {text}"
            if turn.get("end") is not None:
                current["end"] = turn.get("end")
            continue
        current = {
            "speaker": str(turn.get("speaker") or "unknown"),
            "text": text,
            "start": turn.get("start"),
            "end": turn.get("end"),
        }
        windows.append(current)
    return windows


async def build_target_speech_identity_documents(
    turns: List[Dict[str, Any]],
    *,
    user_id: str,
    assistant_id: str,
    media_item: Dict[str, Any],
    target_name: str | None = None,
) -> List[Document]:
    """Extract first-person facts from the target's OWN speech into ``identity``.

    What the target says about themself ("this is the room where I write
    songs", "I'm getting ready for the Grammys") is biographical source about
    the target just as much as what other speakers say about them. Storing the
    verbatim turns under ``quote`` grounds the avatar's style, but the learned
    facts screen (``/avatar_identity_facts``) and identity retrieval only see
    the ``identity`` namespace, so without this pass a monologue or an
    interview taught the avatar nothing it could state as self-knowledge.

    The target turns are windowed by :func:`window_target_speech` and each
    window runs through the same FactRewriter -> FirstPersonRewriter pipeline
    as non-target speech. Every emitted Document is stamped with the target's
    ``speaker`` label, ``spoken_by_target=True`` and the window's timestamps.
    A window that fails extraction is logged and skipped so one bad window
    cannot lose the quotes already produced for the transcript.
    """
    documents: List[Document] = []
    for window in window_target_speech(turns):
        try:
            window_documents = await _build_biographical_identity_documents(
                text_content=window["text"],
                user_id=user_id,
                assistant_id=assistant_id,
                media_item=media_item,
                target_name=target_name,
            )
        except Exception as exc:  # noqa: BLE001 - add-on pass must not fail the upload
            logger.warning(
                "Biographical fact extraction over target speech (speaker=%s) failed: %s",
                window["speaker"],
                exc,
            )
            continue
        for document in window_documents:
            document.metadata["speaker"] = window["speaker"]
            document.metadata["spoken_by_target"] = True
            if window.get("start") is not None:
                document.metadata["start"] = window["start"]
            if window.get("end") is not None:
                document.metadata["end"] = window["end"]
        documents.extend(window_documents)
    return documents


async def process_dialogue_json_to_documents(
    dialogue_payload: Dict[str, Any],
    *,
    user_id: str,
    assistant_id: str,
    media_item: Dict[str, Any],
) -> List[Document]:
    """Convert a diarized dialogue JSON into Documents across three namespaces.

    Outputs:
      * Target quote Documents (one per target turn, verbatim) under
        ``quote`` namespace with timestamps.
      * One adapter conversation Document under ``adapter`` namespace
        containing the full role-converted exchange (target → assistant,
        others → user, consecutive same-role turns concatenated).
      * Identity Documents under ``identity`` namespace, produced by scanning
        the entire transcript for biographical facts about the target via
        :class:`FactRewriterClass` + :class:`FirstPersonRewriterClass`. If
        nothing is said about the target, no identity Documents are emitted.

    ``dialogue_payload`` shape:
        {
            "segments": [
                {"speaker": "<label>", "is_target": bool, "text": str,
                 "start": float, "end": float},
                ...
            ],
            "target_name": Optional[str],
            "speakers": Optional[List[dict]],
        }
    """
    # Coalesce defensively so the helper is correct whether callers pass raw
    # diarizer segments or already-coalesced turns (idempotent).
    segments: List[Dict[str, Any]] = coalesce_segments_by_speaker(
        list(dialogue_payload.get("segments") or [])
    )
    target_name = dialogue_payload.get("target_name")

    documents: List[Document] = []

    # Spec Step 1: summarize the entire scene ONCE so each target statement can
    # be analyzed with the overall situation as situational context.
    scene_summary = await generate_scene_summary(
        _format_dialogue_transcript(segments, target_name=target_name),
        target_name=target_name,
    )

    # Target turns under ``quote`` (verbatim), each carrying its preceding
    # non-target turn as ``adapter_prompt``. Spec Step 2 prep: stamp the scene
    # summary and a guaranteed user-context (synthetic when the target led) onto
    # each so the per-target analyzers run with that context.

    """ Direct Quotes and Question and Answer Dataset """
    target_quote_docs = _build_target_quote_documents_from_dialogue(
        segments,
        user_id=user_id,
        assistant_id=assistant_id,
        media_item=media_item,
        target_name=target_name,
    )
    await _attach_target_analysis_context(
        target_quote_docs, scene_summary=scene_summary
    )
    documents.extend(target_quote_docs)

    # Full role-converted dialogue under ``adapter``.

    """ Create Multi-Turn Dialogue for adapter training """
    adapter_doc = _build_adapter_dialogue_document(
        segments,
        user_id=user_id,
        assistant_id=assistant_id,
        media_item=media_item,
        target_name=target_name,
    )
    if adapter_doc is not None:
        documents.append(adapter_doc)

    # Biographical facts about the target are extracted from each non-target
    # statement individually so per-speaker attribution is preserved on the
    # resulting identity Documents. FactRewriter returns nothing when a
    # non-target statement says nothing about the target, so empty statements
    # produce no Documents and non-target speech never lands in the quote
    # namespace.

    """ Biographical Documents from non-target """
    for seg in segments:
        if seg.get("is_target"):
            continue
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        speaker_label = seg.get("speaker") or "unknown"
        try:
            statement_docs = await _build_biographical_identity_documents(
                text_content=text,
                user_id=user_id,
                assistant_id=assistant_id,
                media_item=media_item,
                target_name=target_name,
            )
        except Exception as exc:
            logger.warning(
                "Biographical fact extraction over non-target statement (speaker=%s) failed: %s",
                speaker_label,
                exc,
            )
            continue
        for doc in statement_docs:
            doc.metadata["speaker"] = speaker_label
            if seg.get("start") is not None:
                doc.metadata["start"] = seg.get("start")
            if seg.get("end") is not None:
                doc.metadata["end"] = seg.get("end")
        documents.extend(statement_docs)

    # The target's own turns are scanned for facts as well, so an interview or
    # a monologue where the target does most of the talking teaches the avatar
    # self-knowledge, not only quotes (the docstring's "entire transcript").
    """ Biographical Documents from the target's own speech """
    documents.extend(
        await build_target_speech_identity_documents(
            segments,
            user_id=user_id,
            assistant_id=assistant_id,
            media_item=media_item,
            target_name=target_name,
        )
    )
    return documents


async def process_nontarget_text_to_identity_documents(
    text_content: str,
    *,
    user_id: str,
    assistant_id: str,
    media_item: Dict[str, Any],
    target_name: Optional[str] = None,
) -> List[Document]:
    """Treat non-target speech as biographical source about the target.

    Used for the single-speaker path when the lone speaker is NOT the target
    (and as the diarization-failure fallback for unidentified audio). Runs the
    FactRewriter -> FirstPersonRewriter pipeline and emits one ``identity``
    Document per first-person fact about the target. Returns ``[]`` when the
    speaker says nothing about the target, so non-target content never becomes
    a quote and produces no document when it carries no facts about the target.

    This deliberately bypasses :func:`process_text_to_document` (whose
    classifier keys on grammatical form, not speaker identity, and would route
    first-person non-target speech into the ``quote`` namespace).
    """
    if not (text_content or "").strip():
        return []

    namespace_filename = media_item.get("metadata", {}).get("namespace_filename", "")
    try:
        documents = await _build_biographical_identity_documents(
            text_content=text_content,
            user_id=user_id,
            assistant_id=assistant_id,
            media_item=media_item,
            target_name=target_name,
        )
    except Exception as exc:
        logger.warning(
            "Non-target biographical extraction failed (%s); no documents emitted",
            exc,
        )
        return []

    for document in documents:
        document.metadata.update({"namespace_filename": namespace_filename})
    return documents


SOURCE_RELATIONS_NOT_INDEXED = ("navigation_or_index", "unrelated_to_avatar")


def source_relation_metadata(situation_response: Dict[str, Any]) -> Dict[str, Any]:
    """Return the avatar-relation fields of a classification that are present.

    The fields are ``source_relation_to_avatar``, ``translator_name`` and
    ``work_title``. A field the classifier left empty is omitted, so a value
    already on the media item metadata (a translator read from an archive
    header) is not overwritten with nothing.
    """
    return {
        field_name: situation_response[field_name]
        for field_name in ("source_relation_to_avatar", "translator_name", "work_title")
        if situation_response.get(field_name)
    }


def _source_not_indexed_document(
    media_item: Dict[str, Any],
    *,
    status: str,
    source_relation_to_avatar: str,
    reason: str,
) -> Document:
    """Build the single marker Document for a crawled item that is not indexed.

    ``status`` is ``rejected`` (the text is not a source for the avatar) or
    ``needs_review`` (the verification could not decide). The conversion node
    reports the marker Document on the media job and indexes nothing.
    """
    item_metadata = media_item.get("metadata", {}) or {}
    return Document(
        page_content="",
        metadata={
            "status": status,
            "source_relation_to_avatar": source_relation_to_avatar,
            "reason": reason,
            "filename": item_metadata.get("filename", ""),
            "namespace_filename": item_metadata.get("namespace_filename", ""),
        },
    )


async def _convert_index_page_crawl_item_to_documents(
    *,
    text_content: str,
    classification_input: str,
    user_id: str,
    assistant_id: str,
    media_item: Dict[str, Any],
    namespace_filename: str,
    avatar_name: str,
    avatar_description: Optional[str],
    source_details: Dict[str, Any],
) -> Dict[str, Any]:
    """Verify one crawled text against the avatar and route the text by the verdict.

    Returns ``{"documents": [...], "situation_response": {...}}``. ``documents``
    is ``None`` only for ``avatar_verbatim_words``: the caller then runs the
    ordinary routing with the classification already paid for.

    Routing by ``source_relation_to_avatar``:
        * ``avatar_work_in_translation`` -> chunked into ``quote``, marked
          ``translated`` and not verbatim, never adapter training data: the
          argument is the avatar's and the wording is the translator's.
        * ``about_avatar`` -> first-person ``identity`` facts about the avatar.
        * ``navigation_or_index`` / ``unrelated_to_avatar`` -> one ``rejected``
          marker Document; nothing is indexed.
        * ``uncertain``, a missing relation, or a failed classification -> one
          ``needs_review`` marker Document; nothing is indexed.
    """
    try:
        situation_response = await ContentSituationClassificationClass().classify(
            classification_input,
            avatar_name=avatar_name,
            avatar_description=avatar_description,
            source_details=source_details,
        )
    except Exception as classification_error:  # noqa: BLE001 - report, never guess
        logger.warning(
            "Avatar relation classification failed for %s: %s",
            (media_item.get("metadata", {}) or {}).get("filename", ""),
            classification_error,
        )
        return {
            "documents": [
                _source_not_indexed_document(
                    media_item,
                    status="needs_review",
                    source_relation_to_avatar="uncertain",
                    reason=f"The verification call failed: {classification_error}",
                )
            ],
            "situation_response": {},
        }

    source_relation = situation_response.get("source_relation_to_avatar") or "uncertain"
    situation_reasoning = str(situation_response.get("reasoning") or "")
    logger.info(
        "Index page crawl item %s -> source_relation_to_avatar=%s",
        (media_item.get("metadata", {}) or {}).get("filename", ""),
        source_relation,
    )

    if source_relation == "avatar_verbatim_words":
        return {"documents": None, "situation_response": situation_response}

    if source_relation in SOURCE_RELATIONS_NOT_INDEXED:
        return {
            "documents": [
                _source_not_indexed_document(
                    media_item,
                    status="rejected",
                    source_relation_to_avatar=source_relation,
                    reason=situation_reasoning,
                )
            ],
            "situation_response": situation_response,
        }

    relation_metadata = {
        "classified_situation": situation_response.get("classified_situation", ""),
        "classification_reasoning": situation_reasoning,
        "is_menu_or_religious_text": False,
        "target_name": avatar_name,
        **source_relation_metadata(situation_response),
        "source_relation_to_avatar": source_relation,
    }

    if source_relation == "avatar_work_in_translation":
        documents = await process_text_media_item_target_for_vectorstore(
            media_item=media_item,
            user_id=user_id,
            assistant_id=assistant_id,
            classification_metadata=relation_metadata,
            use_semantic_chunks=False,
            namespace="quote",
        )
        for document in documents:
            document.metadata.update(
                {
                    "vectorstore_acceptable": True,
                    # The wording of a translation is the translator's, so a
                    # translation is never adapter training data for the
                    # sentence structure of the avatar.
                    "adapter_acceptable": False,
                    "adapter_formatted": False,
                    "analysis_acceptable": True,
                    "synthetic": False,
                    "translated": True,
                    "verbatim_words_of_target": False,
                    "namespace_filename": namespace_filename,
                }
            )
        return {"documents": documents, "situation_response": situation_response}

    if source_relation == "about_avatar":
        documents = await process_nontarget_text_to_identity_documents(
            text_content,
            user_id=user_id,
            assistant_id=assistant_id,
            media_item=media_item,
            target_name=avatar_name,
        )
        for document in documents:
            document.metadata.update(
                {
                    "source_relation_to_avatar": source_relation,
                    "namespace_filename": namespace_filename,
                }
            )
        return {"documents": documents, "situation_response": situation_response}

    return {
        "documents": [
            _source_not_indexed_document(
                media_item,
                status="needs_review",
                source_relation_to_avatar="uncertain",
                reason=situation_reasoning
                or "The verification could not decide how the text relates to the avatar.",
            )
        ],
        "situation_response": situation_response,
    }


def metadata_without_raw_page_markup(metadata: Any) -> Any:
    """Return a copy of ``metadata`` without the ``raw_html`` key.

    A value that is not a dictionary is returned unchanged.
    """
    if not isinstance(metadata, dict):
        return metadata
    return {key: value for key, value in metadata.items() if key != "raw_html"}


async def process_text_to_document(
    metadata,
    user_id,
    assistant_id,
    media_item,
    store: BaseStore,
    namespace_hint: Optional[str] = None,
    avatar_name: Optional[str] = None,
    avatar_description: Optional[str] = None,
) -> List[Document]:
    """Reference-document gate, then content-situation classifier, then route to chunkers.

    ``avatar_name`` and ``avatar_description`` anchor the classification to
    the avatar the text was uploaded for: the content-situation classifier then
    also reports ``source_relation_to_avatar`` (the avatar's verbatim words, a
    work of the avatar in translation, text about the avatar, navigation, or
    unrelated text), which is stamped on every produced Document. A media item
    found by walking an index page (``discovered_by_index_page_crawl``) is
    ROUTED by that relation, see ``_convert_index_page_crawl_item_to_documents``.

    Routing rules:
        * Reference (menu / holy text) -> ``document`` namespace, full chunked text.
        * Biographical/conversational -> ``ContentSituationClassification``:
            - ``biographical_facts`` -> FactRewriter then FirstPersonRewriter,
              one identity Document per first-person statement with full
              provenance metadata (original_statement, extracted_fact,
              rewritten_statement, first_person_statement, synthetic=True).
            - ``tweets_or_quotes`` -> one verbatim Document per line under
              ``quote``.
            - ``monologue`` -> verbatim chunked Document(s)
              under ``quote``.
            - ``dialogue`` -> caller is expected to supply diarized JSON via
              :func:`process_dialogue_json_to_documents`. Plain dialogue text
              WITHOUT diarized segments returns an error Document (speaker
              attribution is impossible until named-speaker formatting lands),
              so the media job reports the failure instead of silently
              completing or misattributing every speaker's words to the avatar.
            - any other / failed classification -> chunked Documents under the
              resolved namespace, never adapter-acceptable.
        * ``namespace_hint`` overrides reference/biographical when supplied
          (e.g. predetermined identity content from images).
    """
    logger.info("process_text_to_document entrypoint")

    text_content = _coerce_classification_input_to_string(media_item.get("content", ""))
    classification_input = _classification_slice(text_content)
    namespace_filename = media_item.get("metadata", {}).get("namespace_filename", "")

    if not text_content.strip():
        logger.warning("Empty text content in media_item; returning no documents")
        return []

    if bool((media_item.get("metadata") or {}).get("reference_media")):
        logger.info(
            "Explicit reference media -> document namespace (no identity analysis)"
        )
        return await store_explicit_reference_media_documents(
            media_item=media_item,
            user_id=user_id,
            assistant_id=assistant_id,
            namespace_filename=namespace_filename,
        )

    # Structured web page. When the source retained raw HTML and the page parses
    # as a single-subject page (a character wiki, a personal homepage), extract
    # the subject's biography and verbatim direct quotes with the parser-first
    # path instead of flattening to plain text. Falls through to the normal text
    # classifiers below when the page is not a subject page or extraction is
    # disabled. namespace_hint (predetermined identity content) bypasses this.
    raw_html = (media_item.get("metadata", {}) or {}).get("raw_html")
    # The raw page markup is working input for the structured web extraction
    # only. Every document builder below copies the media item metadata into
    # each chunk, so the raw page markup is removed from the media item
    # metadata here: a 467 KB book page otherwise stores 467 KB of markup on
    # every one of the chunks of the book page.
    media_item = {
        **media_item,
        "metadata": metadata_without_raw_page_markup(media_item.get("metadata")),
    }
    metadata = metadata_without_raw_page_markup(metadata)
    if raw_html and namespace_hint is None:
        from src.anubis.utils.context import GlobalContext

        if str(
            getattr(GlobalContext(), "structured_web_extraction_enabled", "TRUE")
            or "TRUE"
        ).upper() == "TRUE":
            try:
                from src.subgraphs.process_media_graph.utils.structured_web_extraction import (
                    convert_structured_web_page_to_documents,
                    page_looks_like_subject_page,
                    parse_html_into_structured_blocks,
                )

                source_url = (media_item.get("metadata", {}) or {}).get(
                    "source"
                ) or (media_item.get("metadata", {}) or {}).get("filename", "")
                parsed_page = parse_html_into_structured_blocks(
                    raw_html, url=source_url
                )
                if page_looks_like_subject_page(parsed_page):
                    structured_documents = (
                        await convert_structured_web_page_to_documents(
                            raw_html,
                            url=source_url,
                            user_id=user_id,
                            assistant_id=assistant_id,
                            media_item=media_item,
                        )
                    )
                    if not (
                        len(structured_documents) == 1
                        and structured_documents[0].metadata.get("status")
                        == "error"
                    ):
                        for document in structured_documents:
                            document.metadata.setdefault(
                                "namespace_filename", namespace_filename
                            )
                        return structured_documents
            except Exception as structured_error:  # noqa: BLE001 - fall through
                logger.warning(
                    "structured web extraction failed for %s (%s); falling back "
                    "to plain-text routing",
                    (media_item.get("metadata", {}) or {}).get("filename", ""),
                    structured_error,
                )

    # A media item found by walking an index page is verified against the
    # avatar before anything else: the relation of the text to the avatar
    # decides the route, and text that is not a source for the avatar is
    # rejected instead of stored.
    item_metadata_for_crawl = media_item.get("metadata", {}) or {}
    discovered_by_index_page_crawl = bool(
        item_metadata_for_crawl.get("discovered_by_index_page_crawl")
    ) and namespace_hint is None and bool((avatar_name or "").strip())
    source_details_for_classifier = {
        "address": item_metadata_for_crawl.get("source")
        or item_metadata_for_crawl.get("filename"),
        "title credited by the publisher": item_metadata_for_crawl.get("work_title"),
        "author credited by the publisher": item_metadata_for_crawl.get(
            "work_author_name"
        ),
        "translator credited by the publisher": item_metadata_for_crawl.get(
            "translator_name"
        ),
    }
    verified_situation_response: Optional[dict] = None
    if discovered_by_index_page_crawl:
        crawl_item_outcome = await _convert_index_page_crawl_item_to_documents(
            text_content=text_content,
            classification_input=classification_input,
            user_id=user_id,
            assistant_id=assistant_id,
            media_item=media_item,
            namespace_filename=namespace_filename,
            avatar_name=str(avatar_name),
            avatar_description=avatar_description,
            source_details=source_details_for_classifier,
        )
        if crawl_item_outcome["documents"] is not None:
            return crawl_item_outcome["documents"]
        # The text is the avatar's verbatim words: the ordinary routing below
        # handles the text, reusing the classification already paid for.
        verified_situation_response = crawl_item_outcome["situation_response"]

    if verified_situation_response is not None:
        # The avatar relation outranks the reference gate: a work the avatar
        # authored is the avatar's own material even when the work reads like
        # scripture.
        reference_response: dict = {}
    else:
        reference_classifier = ReferenceDocumentClassificationClass()
        reference_response = await reference_classifier.classify(
            classification_input
        )
    is_menu_or_religious_text = bool(
        reference_response.get("is_menu_or_religious_text", False)
    )
    reference_reasoning = reference_response.get("reasoning", "")

    if is_menu_or_religious_text and namespace_hint is None:
        logger.info(
            "Reference document detected (menu/holy text) -> document namespace"
        )
        classification_metadata = {
            "classified_situation": "proprietary_content",
            "reference_classification_reasoning": reference_reasoning,
            "is_menu_or_religious_text": True,
        }
        documents = await process_text_media_item_target_for_vectorstore(
            media_item=media_item,
            user_id=user_id,
            assistant_id=assistant_id,
            classification_metadata=classification_metadata,
            use_semantic_chunks=False,
            namespace=namespace_hint or "document",
        )
        for document in documents:
            document.metadata.update(
                {
                    "vectorstore_acceptable": True,
                    "namespace_filename": namespace_filename,
                }
            )

        # Scripture-style narrative reaches this reference gate and returns
        # before the dialogue classifier below, but it still contains a named
        # speaker's direct quotes ("And Jesus said unto them, ..."). When
        # enabled, ALSO segment the text with an inferred target so those quotes
        # and the target's biographical facts are captured, in ADDITION to the
        # document-namespace chunks. Best-effort: a failure here must never fail
        # the reference storage that already succeeded.
        from src.anubis.utils.context import GlobalContext

        if str(
            getattr(GlobalContext(), "narrative_speech_extraction_enabled", "TRUE")
            or "TRUE"
        ).upper() == "TRUE":
            try:
                from src.subgraphs.process_media_graph.utils.text_dialogue_segmentation import (
                    convert_text_dialogue_to_documents,
                )

                narrative_documents = await convert_text_dialogue_to_documents(
                    text_content,
                    user_id=user_id,
                    assistant_id=assistant_id,
                    media_item=media_item,
                    classification_target_name=None,
                )
                # Skip the single error Document (no inferable target); append
                # only real quote / adapter / biographical Documents.
                if not (
                    len(narrative_documents) == 1
                    and narrative_documents[0].metadata.get("status") == "error"
                ):
                    for document in narrative_documents:
                        document.metadata.setdefault(
                            "namespace_filename", namespace_filename
                        )
                    documents.extend(narrative_documents)
            except Exception as narrative_error:  # noqa: BLE001 - add-on only
                logger.warning(
                    "narrative speech extraction failed for reference document "
                    "(%s); keeping document-namespace chunks only",
                    narrative_error,
                )
        return documents

    if verified_situation_response is not None:
        situation_response = verified_situation_response
    else:
        situation_classifier = ContentSituationClassificationClass()
        situation_response = await situation_classifier.classify(
            classification_input,
            avatar_name=avatar_name,
            avatar_description=avatar_description,
            source_details=source_details_for_classifier,
        )
    classified_situation = situation_response.get("classified_situation", "")
    situation_reasoning = situation_response.get("reasoning", "")
    target_name = situation_response.get("target_name")
    if verified_situation_response is not None:
        # Verified as the avatar's verbatim words: the avatar is the target.
        target_name = avatar_name

    classification_metadata = {
        "classified_situation": classified_situation,
        "classification_reasoning": situation_reasoning,
        "reference_classification_reasoning": reference_reasoning,
        "is_menu_or_religious_text": False,
        "target_name": target_name,
        **source_relation_metadata(situation_response),
    }

    if namespace_hint is not None:
        target_namespace = namespace_hint
    elif classified_situation == "biographical_facts":
        target_namespace = "identity"
    elif classified_situation in ("tweets_or_quotes", "monologue"):
        target_namespace = "quote"
    elif classified_situation == "dialogue":
        target_namespace = "dialogue"
    else:
        target_namespace = "document"

    logger.info(
        "ContentSituationClassification: %s -> namespace=%s",
        classified_situation,
        target_namespace,
    )

    # Biographical facts: extract atomic facts, lawsuit-safer rewrite, then
    # convert to first person. Each first-person statement becomes one
    # identity Document with full provenance preserved in metadata.
    if classified_situation == "biographical_facts" and namespace_hint is None:
        try:
            documents = await _build_biographical_identity_documents(
                text_content=text_content,
                user_id=user_id,
                assistant_id=assistant_id,
                media_item=media_item,
                target_name=target_name,
            )
            # Expected metadata:
            # analysis_acceptable: True
            # namespace: identity (statements in first person about the target)
            # Analysis acceptable: True
            # adapter_acceptable: False (not creating synthetic prompt questions)
            # synthetic: True (identified facts with structured llm and rewrote the facts to first person)
            # classified_situation: biographical_facts
            for document in documents:
                document.metadata.update(
                    {
                        "classification_reasoning": situation_reasoning,
                        "reference_classification_reasoning": reference_reasoning,
                        "is_menu_or_religious_text": False,
                        "namespace_filename": namespace_filename,
                    }
                )
            return documents
        except Exception as exc:
            logger.warning(
                "biographical_facts rewriter pipeline failed (%s); "
                "falling back to chunked identity Documents",
                exc,
            )
            # Fall through to chunked path so we still capture content.

    # Every routing branch below assigns ``documents``; initialize so a failed
    # classification (empty ``classified_situation``) or the biographical-facts
    # fallthrough cannot raise UnboundLocalError at the shared return below.
    documents: List[Document] = []

    # Handle quotes-per-line text document
    item_metadata = media_item.get("metadata", {}) or {}
    explicit_quotes_per_line = bool(item_metadata.get("quotes_per_line"))
    quotes_per_line_detected = (
        classified_situation == "tweets_or_quotes"
        and _is_quotes_per_line_text(text_content)
    )

    if (
        explicit_quotes_per_line or quotes_per_line_detected
    ) and target_namespace == "quote":
        logger.info(
            "Detected quotes-per-line text (explicit=%s, heuristic=%s) -> 1 Document/line",
            explicit_quotes_per_line,
            quotes_per_line_detected,
        )
        classification_metadata["quotes_per_line"] = True
        # presume the target is the only person for each line in the text content if the text is not labeled and only a single line of text per line (one statement per line)
        documents = _build_quote_documents_per_line(
            text_content=text_content,
            user_id=user_id,
            assistant_id=assistant_id,
            media_item=media_item,
            classification_metadata=classification_metadata,
        )
        # NOTE: the direct-quote cloud is NOT recalibrated here any more. Doing it
        # per media item refit the avatar's whole quote corpus once per file, so a
        # batch of N uploads paid N quadratic fits and discarded all but the last.
        # ``_calibrate_ground_truth_after_batch`` (src/api/media_jobs.py) now runs
        # exactly one fit after the whole batch finishes indexing, which also means
        # it sees these Documents already in the store rather than having to
        # receive them as an argument.

        # Expected metadata (treated same as quotes below in next classified situation; only target information): 
        # vectorstore_acceptable: True
        # adapter_acceptable: True
        # adapter_formatted: False
        # analysis_acceptable: True
        # synthetic: False
        # namespace_filename: namespace_filename
        # namespace: quote

    elif classified_situation in ("monologue", "tweets_or_quotes"):
        # Monologue or tweets or quotes -> quote namespace
        documents = await process_text_media_item_target_for_vectorstore(
            media_item=media_item,
            user_id=user_id,
            assistant_id=assistant_id,
            classification_metadata=classification_metadata,
            use_semantic_chunks=False,
            namespace=target_namespace,
        )
        for document in documents:
            document.metadata.update(
                {
                    "vectorstore_acceptable": True,
                    "adapter_acceptable": classified_situation
                    in ("monologue", "tweets_or_quotes"),
                    "adapter_formatted": False,  # will be processed to create prompt synthetic questions for the adapter namespace
                    "analysis_acceptable": True,
                    "synthetic": False,
                    "namespace_filename": namespace_filename,  # identity namespace
                }
            )

    elif classified_situation == "dialogue":
        # ``process_dialogue_json_to_documents`` consumes DIARIZED segments
        # (``{"segments": [...]}``). When the payload already carries attributed
        # segments (the audio branch), use that path unchanged. Plain-text
        # dialogue (a pasted transcript, a film or interview script) has no
        # speaker attribution, so segment the text into golden-format speaker
        # turns with the target inferred from content, then route the SAME
        # dialogue pipeline over the produced segments.
        if isinstance(media_item.get("segments"), list):
            documents = await process_dialogue_json_to_documents(
                dialogue_payload=media_item,
                user_id=user_id,
                assistant_id=assistant_id,
                media_item=media_item,
            )
        else:
            from src.subgraphs.process_media_graph.utils.text_dialogue_segmentation import (
                convert_text_dialogue_to_documents,
            )

            documents = await convert_text_dialogue_to_documents(
                text_content,
                user_id=user_id,
                assistant_id=assistant_id,
                media_item=media_item,
                classification_target_name=(
                    target_name
                    if situation_response.get("has_identifiable_target")
                    else None
                ),
            )
            # The segmenter returns a single error Document when no target can
            # be inferred; surface it directly without the acceptable-flags
            # stamping below.
            if len(documents) == 1 and documents[0].metadata.get("status") == "error":
                return documents
        for document in documents:
            document.metadata.update(
                {
                    "vectorstore_acceptable": True,
                    "adapter_acceptable": True,
                    "adapter_formatted": False,
                    "synthetic": False,
                    "namespace_filename": namespace_filename,
                }
            )

    else:
        # Classification failed (empty label) or a handled label fell through
        # (for example the biographical-facts rewriter pipeline failed above).
        # Capture the content as plain chunked Documents under the resolved
        # namespace so the upload still lands, but never mark the chunks
        # adapter-acceptable: unattributed text must not enter the quote /
        # adapter training data.
        logger.warning(
            "No routing branch matched classified_situation=%r; "
            "chunking into namespace=%s as a fallback",
            classified_situation,
            target_namespace,
        )
        documents = await process_text_media_item_target_for_vectorstore(
            media_item=media_item,
            user_id=user_id,
            assistant_id=assistant_id,
            classification_metadata=classification_metadata,
            use_semantic_chunks=False,
            namespace=target_namespace,
        )
        for document in documents:
            document.metadata.update(
                {
                    "vectorstore_acceptable": True,
                    "adapter_acceptable": False,
                    "analysis_acceptable": False,
                    "synthetic": False,
                    "namespace_filename": namespace_filename,
                }
            )

    for document in documents:
        document.metadata.update({"namespace_filename": namespace_filename})
    return documents
