"""Find the primary sources an index page links to.

An index page (a list of the works of one author, a table of contents) is not
content. The content is behind the links of the index page. The media pipeline
reads a web page as one article and follows no link, so an index page handed to
the media pipeline as an ordinary address stores the link titles of the index
page as if the link titles were the words of the avatar.

``discover_primary_source_links`` walks out from one index page and returns the
addresses that hold the works, so each work enters the media pipeline as an
upload item of the work's own. The walk is bounded four ways:

* **Same host only.** A link to another host is never followed.
* **Depth.** The index page is depth zero; a page linked from the index page is
  depth one.
* **Pages.** One ceiling on every page the walk fetches.
* **Relevance.** A linked page that is not a table of contents is kept only
  when the existing relevance judgement says the linked page is about the
  avatar, so a navigation page (a help page, a search page) is dropped.

A linked page that is a table of contents is never ingested as content. When
the table of contents offers the whole work as one plain-text file, the
plain-text file is the single source of the work and the part pages are
skipped: the whole-work file and the part pages hold the same words.

Each address the walk keeps is verified again by the media pipeline (the
content situation classifier decides how the text of the address relates to the
avatar), so the walk only has to be a good filter, not the final judge.
"""

from __future__ import annotations

import asyncio
import logging
import posixpath
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_REQUEST_TIMEOUT_SECONDS = 30.0
_REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; index-page-reader)"}
_PLAIN_TEXT_SUFFIXES = (".txt",)
_NEVER_FOLLOWED_SUFFIXES = (
    ".css",
    ".gif",
    ".ico",
    ".jpeg",
    ".jpg",
    ".js",
    ".png",
    ".svg",
    ".zip",
)

FetchPage = Callable[[str], Awaitable[Optional["FetchedPage"]]]
JudgePage = Callable[[str, str], Awaitable[Dict[str, Any]]]


@dataclass(frozen=True)
class FetchedPage:
    """One fetched address: the final status, the content type and the body text."""

    url: str
    status_code: int
    content_type: str
    text: str


@dataclass(frozen=True)
class PrimarySourceLink:
    """One address the walk decided holds a work, and how the walk reached the address."""

    url: str
    discovered_on: str
    kind: str  # "whole_work_plain_text" | "work_part_page" | "content_page"


@dataclass
class IndexPageCrawlOutcome:
    """What one walk found: the kept addresses and every address the walk dropped."""

    index_page_url: str
    primary_source_links: List[PrimarySourceLink] = field(default_factory=list)
    dropped: List[Dict[str, str]] = field(default_factory=list)
    pages_fetched: int = 0


def _path_of(url: str) -> str:
    return urlparse(url).path or "/"


def _host_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def _stem_of(url: str) -> str:
    """Return the file name of ``url`` without the final extension."""
    file_name = posixpath.basename(_path_of(url))
    stem, _extension = posixpath.splitext(file_name)
    return stem


def same_host_links(page_url: str, markup: str) -> List[str]:
    """Return the links of a page that stay on the host of the page, in page order.

    A relative link is resolved against ``page_url``. A link to the page
    itself, a duplicate link, and a link to a style sheet, a script or an image
    are left out.
    """
    from src.anubis.utils.connected_accounts.website_tools import extract_links

    page_host = _host_of(page_url)
    seen: set[str] = {page_url}
    kept: List[str] = []
    for link in extract_links(markup, page_url):
        parsed_link = urlparse(link)
        if parsed_link.scheme not in ("http", "https"):
            continue
        if (parsed_link.hostname or "").lower() != page_host:
            continue
        if _path_of(link).lower().endswith(_NEVER_FOLLOWED_SUFFIXES):
            continue
        if link in seen:
            continue
        seen.add(link)
        kept.append(link)
    return kept


def parts_of_the_same_work(page_url: str, links: List[str]) -> List[str]:
    """Return the links that are parts of the work the page at ``page_url`` introduces.

    A part lives in the same directory as the page and the file name of the
    part starts with the file name stem of the page followed by a dot:
    ``nicomachaen.html`` introduces ``nicomachaen.1.i.html`` and
    ``nicomachaen.mb.txt``.
    """
    page_directory = posixpath.dirname(_path_of(page_url))
    page_stem = _stem_of(page_url)
    if not page_stem:
        return []
    parts: List[str] = []
    for link in links:
        if posixpath.dirname(_path_of(link)) != page_directory:
            continue
        file_name = posixpath.basename(_path_of(link))
        if file_name.startswith(f"{page_stem}."):
            parts.append(link)
    return parts


async def fetch_page_with_public_host_guard(url: str) -> Optional[FetchedPage]:
    """Fetch one address, checking the host of every redirect, or return ``None``."""
    import httpx

    from src.anubis.utils.net.url_safety import (
        UnsafeUrlError,
        get_with_public_host_guard,
    )

    try:
        async with httpx.AsyncClient(
            follow_redirects=False, timeout=_REQUEST_TIMEOUT_SECONDS
        ) as client:
            response = await get_with_public_host_guard(
                client, url, headers=_REQUEST_HEADERS
            )
    except (UnsafeUrlError, httpx.HTTPError) as fetch_error:
        logger.info("Index page crawl could not fetch %s: %s", url, fetch_error)
        return None
    return FetchedPage(
        url=url,
        status_code=response.status_code,
        content_type=(response.headers.get("content-type") or "")
        .split(";")[0]
        .strip()
        .lower(),
        text=response.text,
    )


async def discover_primary_source_links(
    index_page_url: str,
    *,
    judge_page: JudgePage,
    maximum_depth: int = 2,
    maximum_pages: int = 100,
    request_delay_seconds: float = 0.5,
    relevance_minimum_score: float = 0.5,
    fetch_page: FetchPage = fetch_page_with_public_host_guard,
) -> IndexPageCrawlOutcome:
    """Walk out from ``index_page_url`` and return the addresses that hold works.

    ``judge_page(url, page_text)`` returns the relevance verdict of one page
    (the ``is_about_target`` and ``relevance`` keys are read). ``fetch_page``
    is injectable so a test supplies pages without a network.

    Pages are fetched one at a time with ``request_delay_seconds`` between
    fetches, because the walk reads one small public host.
    """
    outcome = IndexPageCrawlOutcome(index_page_url=index_page_url)
    kept_urls: set[str] = set()

    def keep(url: str, discovered_on: str, kind: str) -> None:
        if url in kept_urls:
            return
        kept_urls.add(url)
        outcome.primary_source_links.append(
            PrimarySourceLink(url=url, discovered_on=discovered_on, kind=kind)
        )

    def drop(url: str, reason: str) -> None:
        outcome.dropped.append({"url": url, "reason": reason})

    async def fetch_within_budget(url: str) -> Optional[FetchedPage]:
        if outcome.pages_fetched >= max(1, maximum_pages):
            drop(url, "The page ceiling of the crawl was reached.")
            return None
        if outcome.pages_fetched > 0 and request_delay_seconds > 0:
            await asyncio.sleep(request_delay_seconds)
        outcome.pages_fetched += 1
        fetched_page = await fetch_page(url)
        if fetched_page is None:
            drop(url, "The address could not be fetched.")
            return None
        if fetched_page.status_code != 200:
            drop(url, f"The address answered {fetched_page.status_code}.")
            return None
        return fetched_page

    index_page = await fetch_within_budget(index_page_url)
    if index_page is None:
        return outcome

    visited: set[str] = {index_page_url}
    frontier: List[tuple[str, str]] = [
        (link, index_page_url)
        for link in same_host_links(index_page_url, index_page.text)
    ]
    depth = 1
    while frontier and depth <= max(1, maximum_depth):
        next_frontier: List[tuple[str, str]] = []
        for link, discovered_on in frontier:
            if link in visited:
                continue
            visited.add(link)

            # A plain-text file linked straight from an index page is a work.
            if _path_of(link).lower().endswith(_PLAIN_TEXT_SUFFIXES):
                keep(link, discovered_on, "whole_work_plain_text")
                continue

            linked_page = await fetch_within_budget(link)
            if linked_page is None:
                continue
            if linked_page.content_type.startswith("text/plain"):
                keep(link, discovered_on, "whole_work_plain_text")
                continue

            linked_page_links = same_host_links(link, linked_page.text)
            work_parts = parts_of_the_same_work(link, linked_page_links)
            if work_parts:
                # The linked page is a table of contents: the linked page is
                # never content. One whole-work plain-text file stands for
                # every part page, because the plain-text file and the part
                # pages hold the same words.
                plain_text_parts = [
                    part
                    for part in work_parts
                    if _path_of(part).lower().endswith(_PLAIN_TEXT_SUFFIXES)
                ]
                if plain_text_parts:
                    keep(plain_text_parts[0], link, "whole_work_plain_text")
                else:
                    for part in work_parts:
                        visited.add(part)
                        keep(part, link, "work_part_page")
                continue

            verdict = await judge_page(link, linked_page.text)
            is_about_avatar = bool(verdict.get("is_about_target"))
            relevance = float(verdict.get("relevance") or 0.0)
            if not is_about_avatar or relevance < relevance_minimum_score:
                # A page that is not about the avatar is dropped together with
                # the links of the page: the links lead further away.
                drop(
                    link,
                    str(verdict.get("reasoning") or "The page is not about the avatar."),
                )
                continue
            keep(link, discovered_on, "content_page")
            if bool(verdict.get("worth_following")):
                next_frontier.extend(
                    (next_link, link)
                    for next_link in linked_page_links
                    if next_link not in visited
                )
        frontier = next_frontier
        depth += 1

    return outcome


__all__ = [
    "FetchedPage",
    "IndexPageCrawlOutcome",
    "PrimarySourceLink",
    "discover_primary_source_links",
    "fetch_page_with_public_host_guard",
    "parts_of_the_same_work",
    "same_host_links",
]
