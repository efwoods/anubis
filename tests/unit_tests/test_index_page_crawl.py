"""The index page crawl: which links of an index page hold primary sources."""

import pytest

from src.anubis.utils.web_crawl.index_page_crawl import (
    FetchedPage,
    discover_primary_source_links,
    parts_of_the_same_work,
    same_host_links,
)
from src.anubis.utils.web_crawl.text_archives import read_archived_work

INDEX_PAGE_URL = "https://archive.example/Browse/browse-Author.html"
INDEX_PAGE_MARKUP = """
<A HREF="/index.html">Home</A>
<A HREF="/Help/general.html">Help</A>
<A HREF="/Author/ethics.html">Ethics</A>
<A HREF="/Author/politics.html">Politics</A>
<A HREF="/Author/letter.html">A letter</A>
<A HREF="https://elsewhere.example/Author/other.html">Elsewhere</A>
<A HREF="mailto:someone@archive.example">Mail</A>
<A HREF="/style.css">Style</A>
"""
ETHICS_TABLE_OF_CONTENTS = """
<A HREF="/index.html">Home</A>
<A HREF="ethics.1.i.html">Book I</A>
<A HREF="ethics.2.ii.html">Book II</A>
<A HREF="ethics.mb.txt">Download</A>
"""
POLITICS_TABLE_OF_CONTENTS = """
<A HREF="politics.1.one.html">Book One</A>
<A HREF="politics.2.two.html">Book Two</A>
"""
PAGES = {
    INDEX_PAGE_URL: INDEX_PAGE_MARKUP,
    "https://archive.example/index.html": "<p>Welcome to the archive of many authors.</p>",
    "https://archive.example/Help/general.html": "<p>How to search.</p>",
    "https://archive.example/Author/ethics.html": ETHICS_TABLE_OF_CONTENTS,
    "https://archive.example/Author/politics.html": POLITICS_TABLE_OF_CONTENTS,
    "https://archive.example/Author/letter.html": "<p>A letter the author wrote.</p>",
}


def page_fetcher(fetched_urls: list):
    async def fetch_page(url: str):
        fetched_urls.append(url)
        if url not in PAGES:
            return FetchedPage(url=url, status_code=404, content_type="text/html", text="")
        return FetchedPage(
            url=url, status_code=200, content_type="text/html", text=PAGES[url]
        )

    return fetch_page


async def judge_only_the_letter_is_about_the_avatar(url: str, page_text: str) -> dict:
    is_letter = url.endswith("/letter.html")
    return {
        "is_about_target": is_letter,
        "relevance": 0.9 if is_letter else 0.0,
        "worth_following": False,
        "reasoning": "judged by the test",
    }


def test_same_host_links_resolves_relative_links_and_stays_on_the_host():
    links = same_host_links(INDEX_PAGE_URL, INDEX_PAGE_MARKUP)
    assert "https://archive.example/Author/ethics.html" in links
    assert all(link.startswith("https://archive.example/") for link in links)
    assert not any(link.endswith(".css") for link in links)
    assert not any(link.startswith("mailto:") for link in links)


def test_parts_of_the_same_work_matches_the_stem_and_not_a_longer_name():
    links = [
        "https://archive.example/Author/ethics.1.i.html",
        "https://archive.example/Author/ethics.mb.txt",
        "https://archive.example/Author/ethics_of_another_work.html",
        "https://archive.example/Other/ethics.1.i.html",
    ]
    assert parts_of_the_same_work(
        "https://archive.example/Author/ethics.html", links
    ) == [
        "https://archive.example/Author/ethics.1.i.html",
        "https://archive.example/Author/ethics.mb.txt",
    ]


@pytest.mark.asyncio
async def test_crawl_keeps_one_source_per_work_and_never_the_index_page():
    fetched_urls: list = []
    outcome = await discover_primary_source_links(
        INDEX_PAGE_URL,
        judge_page=judge_only_the_letter_is_about_the_avatar,
        request_delay_seconds=0,
        fetch_page=page_fetcher(fetched_urls),
    )
    kept = {link.url: link.kind for link in outcome.primary_source_links}
    assert kept == {
        # The whole-work plain-text file stands for the part pages of the work.
        "https://archive.example/Author/ethics.mb.txt": "whole_work_plain_text",
        # A work with no plain-text file is taken part page by part page.
        "https://archive.example/Author/politics.1.one.html": "work_part_page",
        "https://archive.example/Author/politics.2.two.html": "work_part_page",
        # A page that is not a table of contents is kept when judged relevant.
        "https://archive.example/Author/letter.html": "content_page",
    }
    assert INDEX_PAGE_URL not in kept
    dropped_urls = {dropped["url"] for dropped in outcome.dropped}
    assert "https://archive.example/index.html" in dropped_urls
    assert "https://archive.example/Help/general.html" in dropped_urls
    # Neither a part page nor the plain-text file is fetched during discovery.
    assert not any(".1." in url or url.endswith(".txt") for url in fetched_urls)
    assert not any("elsewhere.example" in url for url in fetched_urls)


@pytest.mark.asyncio
async def test_crawl_stops_fetching_at_the_page_ceiling():
    fetched_urls: list = []
    outcome = await discover_primary_source_links(
        INDEX_PAGE_URL,
        judge_page=judge_only_the_letter_is_about_the_avatar,
        maximum_pages=2,
        request_delay_seconds=0,
        fetch_page=page_fetcher(fetched_urls),
    )
    assert len(fetched_urls) == 2
    assert outcome.pages_fetched == 2
    assert any("ceiling" in dropped["reason"] for dropped in outcome.dropped)


@pytest.mark.asyncio
async def test_crawl_of_an_unreachable_index_page_keeps_nothing():
    async def fetch_nothing(url: str):
        return None

    outcome = await discover_primary_source_links(
        INDEX_PAGE_URL,
        judge_page=judge_only_the_letter_is_about_the_avatar,
        request_delay_seconds=0,
        fetch_page=fetch_nothing,
    )
    assert outcome.primary_source_links == []


ARCHIVE_TEXT = """Provided by The Internet Classics Archive.
See bottom for copyright. Available online at
    http://classics.mit.edu//Aristotle/nicomachaen.html

Nicomachean Ethics
By Aristotle


Translated by W. D. Ross

----------------------------------------------------------------------

BOOK I

Every art and every inquiry is thought to aim at some good.

THE END

----------------------------------------------------------------------

Copyright statement:
The Internet Classics Archive by Daniel C. Stevenson, Web Atomics.
"""


def test_archive_header_becomes_metadata_and_is_removed_from_the_body():
    archived_work = read_archived_work(
        "https://classics.mit.edu/Aristotle/nicomachaen.mb.txt", ARCHIVE_TEXT
    )
    assert archived_work.metadata() == {
        "work_title": "Nicomachean Ethics",
        "work_author_name": "Aristotle",
        "translator_name": "W. D. Ross",
    }
    assert archived_work.body.startswith("BOOK I")
    assert archived_work.body.endswith("THE END")
    assert "Translated by" not in archived_work.body
    assert "Copyright" not in archived_work.body


def test_text_from_an_unregistered_host_is_returned_whole():
    archived_work = read_archived_work("https://other.example/work.txt", ARCHIVE_TEXT)
    assert archived_work.metadata() == {}
    assert "Translated by W. D. Ross" in archived_work.body


def test_work_from_registered_text_archive_is_not_sent_to_upload_moderation():
    """A historical work from a registered archive is never judged; any other document is."""
    from langchain_core.documents import Document

    from src.subgraphs.moderation_graph.media_node import _documents_under_review

    archived_work_document = Document(
        page_content="Hence slavery is natural for some.",
        metadata={
            "source": "https://classics.mit.edu/Aristotle/politics.mb.txt",
            "work_author_name": "Aristotle",
        },
    )
    same_host_without_archive_header = Document(
        page_content="A page with no archive header.",
        metadata={"source": "https://classics.mit.edu/Aristotle/politics.html"},
    )
    other_host_claiming_an_author = Document(
        page_content="A page from an unregistered host.",
        metadata={
            "source": "https://example.com/politics.txt",
            "work_author_name": "Aristotle",
        },
    )

    documents_under_review = _documents_under_review(
        {
            "vectorstore_documents_to_be_indexed": [
                archived_work_document,
                same_host_without_archive_header,
                other_host_claiming_an_author,
            ]
        }
    )

    assert documents_under_review == [
        same_host_without_archive_header,
        other_host_claiming_an_author,
    ]
