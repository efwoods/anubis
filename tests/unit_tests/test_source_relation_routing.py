"""Routing of text by how the text relates to the avatar, and raw markup removal."""

from unittest.mock import AsyncMock

import pytest
from langchain_core.documents import Document

import src.subgraphs.process_media_graph.utils.helper_functions as helper_functions
from src.anubis.utils.context import GlobalContext

TREATISE_TEXT = (
    "Every art and every inquiry, and similarly every action and pursuit, is "
    "thought to aim at some good. " * 40
)


def crawled_media_item(**extra_metadata) -> dict:
    return {
        "type": "text",
        "content": TREATISE_TEXT,
        "metadata": {
            "filename": "https://archive.example/Author/ethics.mb.txt",
            "source": "https://archive.example/Author/ethics.mb.txt",
            "namespace_filename": "ethics-namespace",
            "discovered_by_index_page_crawl": True,
            "translator_name": "W. D. Ross",
            "work_title": "Nicomachean Ethics",
            **extra_metadata,
        },
    }


class StubSituationClassifier:
    """Stands in for the content situation classifier and records every call."""

    response: dict = {}
    calls: list = []

    async def classify(self, input_str, **keyword_arguments):
        type(self).calls.append({"input": input_str, **keyword_arguments})
        if isinstance(type(self).response, Exception):
            raise type(self).response
        return dict(type(self).response)


@pytest.fixture
def stub_classifiers(monkeypatch):
    StubSituationClassifier.calls = []
    monkeypatch.setattr(
        helper_functions, "ContentSituationClassificationClass", StubSituationClassifier
    )
    reference_classifier = AsyncMock()
    reference_classifier.classify = AsyncMock(
        return_value={"is_menu_or_religious_text": False, "reasoning": ""}
    )
    monkeypatch.setattr(
        helper_functions,
        "ReferenceDocumentClassificationClass",
        lambda: reference_classifier,
    )
    return reference_classifier


async def convert(media_item: dict, **keyword_arguments):
    return await helper_functions.process_text_to_document(
        metadata=media_item["metadata"],
        user_id="user-1",
        assistant_id="avatar-1",
        media_item=media_item,
        store=None,
        **keyword_arguments,
    )


@pytest.mark.asyncio
async def test_translated_work_becomes_translated_quotes_and_never_adapter_data(
    stub_classifiers,
):
    StubSituationClassifier.response = {
        "classified_situation": "monologue",
        "reasoning": "A treatise credited to the avatar with a translator.",
        "has_identifiable_target": True,
        "target_name": None,
        "source_relation_to_avatar": "avatar_work_in_translation",
        "translator_name": "W. D. Ross",
        "work_title": "Nicomachean Ethics",
    }
    documents = await convert(
        crawled_media_item(),
        avatar_name="Aristotle",
        avatar_description="Ancient Greek philosopher",
    )
    assert documents
    for document in documents:
        assert document.metadata["namespace"] == "quote"
        assert document.metadata["source_relation_to_avatar"] == (
            "avatar_work_in_translation"
        )
        assert document.metadata["translated"] is True
        assert document.metadata["verbatim_words_of_target"] is False
        assert document.metadata["adapter_acceptable"] is False
        assert document.metadata["translator_name"] == "W. D. Ross"
        assert document.metadata["target_name"] == "Aristotle"
    # The avatar and the credited translator reach the classifier.
    classifier_call = StubSituationClassifier.calls[0]
    assert classifier_call["avatar_name"] == "Aristotle"
    assert (
        classifier_call["source_details"]["translator credited by the publisher"]
        == "W. D. Ross"
    )
    # One classification call, and the reference gate is not consulted.
    assert len(StubSituationClassifier.calls) == 1
    stub_classifiers.classify.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source_relation, expected_status",
    [
        ("navigation_or_index", "rejected"),
        ("unrelated_to_avatar", "rejected"),
        ("uncertain", "needs_review"),
        (None, "needs_review"),
    ],
)
async def test_text_that_is_not_a_source_for_the_avatar_is_not_indexed(
    stub_classifiers, source_relation, expected_status
):
    StubSituationClassifier.response = {
        "classified_situation": "tweets_or_quotes",
        "reasoning": "A list of link titles.",
        "has_identifiable_target": False,
        "target_name": None,
        "source_relation_to_avatar": source_relation,
        "translator_name": None,
        "work_title": None,
    }
    documents = await convert(crawled_media_item(), avatar_name="Aristotle")
    assert len(documents) == 1
    assert documents[0].metadata["status"] == expected_status
    assert documents[0].page_content == ""


@pytest.mark.asyncio
async def test_failed_verification_is_reported_for_review_and_not_guessed(
    stub_classifiers,
):
    StubSituationClassifier.response = RuntimeError("model unavailable")
    documents = await convert(crawled_media_item(), avatar_name="Aristotle")
    assert [document.metadata["status"] for document in documents] == ["needs_review"]


@pytest.mark.asyncio
async def test_text_about_the_avatar_becomes_identity_facts_named_for_the_avatar(
    stub_classifiers, monkeypatch
):
    StubSituationClassifier.response = {
        "classified_situation": "biographical_facts",
        "reasoning": "An encyclopedia article about the avatar.",
        "has_identifiable_target": True,
        "target_name": "Aristotle",
        "source_relation_to_avatar": "about_avatar",
        "translator_name": None,
        "work_title": None,
    }
    identity_builder = AsyncMock(
        return_value=[Document(page_content="I was born in Stagira.", metadata={})]
    )
    monkeypatch.setattr(
        helper_functions,
        "process_nontarget_text_to_identity_documents",
        identity_builder,
    )
    documents = await convert(crawled_media_item(), avatar_name="Aristotle")
    assert identity_builder.await_args.kwargs["target_name"] == "Aristotle"
    assert documents[0].metadata["source_relation_to_avatar"] == "about_avatar"


@pytest.mark.asyncio
async def test_verbatim_words_take_the_ordinary_route_with_one_classification_call(
    stub_classifiers,
):
    StubSituationClassifier.response = {
        "classified_situation": "monologue",
        "reasoning": "The avatar's own essay in the original language.",
        "has_identifiable_target": True,
        "target_name": None,
        "source_relation_to_avatar": "avatar_verbatim_words",
        "translator_name": None,
        "work_title": None,
    }
    documents = await convert(crawled_media_item(), avatar_name="Ada Lovelace")
    assert documents
    assert len(StubSituationClassifier.calls) == 1
    for document in documents:
        assert document.metadata["namespace"] == "quote"
        assert document.metadata["adapter_acceptable"] is True
        assert document.metadata["target_name"] == "Ada Lovelace"
        assert document.metadata["source_relation_to_avatar"] == "avatar_verbatim_words"


@pytest.mark.asyncio
async def test_direct_upload_is_not_rerouted_by_the_relation(stub_classifiers):
    """Only an item found by an index page crawl is routed by the relation."""
    StubSituationClassifier.response = {
        "classified_situation": "monologue",
        "reasoning": "A journal entry.",
        "has_identifiable_target": False,
        "target_name": None,
        "source_relation_to_avatar": "unrelated_to_avatar",
        "translator_name": None,
        "work_title": None,
    }
    media_item = crawled_media_item()
    del media_item["metadata"]["discovered_by_index_page_crawl"]
    documents = await convert(media_item, avatar_name="Aristotle")
    assert documents
    for document in documents:
        assert document.metadata.get("status") != "rejected"
        assert document.metadata["namespace"] == "quote"
        assert document.metadata["source_relation_to_avatar"] == "unrelated_to_avatar"
    stub_classifiers.classify.assert_awaited()


@pytest.mark.asyncio
async def test_raw_page_markup_is_never_copied_into_a_document(stub_classifiers):
    StubSituationClassifier.response = {
        "classified_situation": "monologue",
        "reasoning": "An essay.",
        "has_identifiable_target": False,
        "target_name": None,
        "source_relation_to_avatar": None,
        "translator_name": None,
        "work_title": None,
    }
    raw_page_markup = "<html><body>" + ("<i>markup</i>" * 10_000) + "</body></html>"
    media_item = crawled_media_item(raw_html=raw_page_markup)
    del media_item["metadata"]["discovered_by_index_page_crawl"]
    documents = await convert(media_item)
    assert documents
    for document in documents:
        assert "raw_html" not in document.metadata
        assert len(str(document.metadata)) < 5_000
    # The caller's media item still holds the raw page markup.
    assert media_item["metadata"]["raw_html"] == raw_page_markup


def test_document_analysis_is_off_by_default():
    assert (
        GlobalContext.__dataclass_fields__["enable_document_analysis"].default
        == "FALSE"
    )


def test_avatar_context_block_is_empty_without_an_avatar_name():
    from src.anubis.utils.classes.ContentSituationClassificationClass import (
        ContentSituationClassificationClass,
    )

    build = ContentSituationClassificationClass.build_avatar_context_block
    assert build(None) == ""
    block = build("Aristotle", "Ancient Greek philosopher", {"address": "https://x"})
    assert "<AVATAR>" in block and "name: Aristotle" in block
    assert "<SOURCE>" in block and "address: https://x" in block
