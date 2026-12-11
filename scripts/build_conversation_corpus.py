#!/usr/bin/env python
"""Build the conversation corpus of one podcast host from published transcripts.

Reads the lexfridman.com index page and sitemap, fetches every published
transcript page once (each page is kept on disk, so a second build fetches
nothing), and writes role-converted episodes plus a split manifest:

    data/conversation_corpus/<corpus name>/pages/*.html        fetched pages
    data/conversation_corpus/<corpus name>/episodes/<id>.json  one episode
    data/conversation_corpus/<corpus name>/split_manifest.json train / development / test

No model is called and no audio is downloaded: the build costs nothing.

    .venv/bin/python scripts/build_conversation_corpus.py
    .venv/bin/python scripts/build_conversation_corpus.py --maximum-episodes 5
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import sys
from typing import List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.anubis.utils.evaluation.conversation_corpus import (  # noqa: E402
    SPLIT_NAMES,
    ConversationEpisode,
    assign_episode_splits,
    build_conversation_episode,
    write_conversation_corpus,
)
from src.anubis.utils.speech.published_transcripts import (  # noqa: E402
    PublishedEpisode,
    _fetch_text,
    list_lex_fridman_transcript_episodes,
    parse_lex_fridman_transcript_page,
    title_of_transcript_page,
    transcript_urls_in_sitemap,
    video_id_of_transcript_page,
)

INDEX_URL = "https://lexfridman.com/podcast"
SITEMAP_URL = "https://lexfridman.com/post-sitemap.xml"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--avatar-name", default="Lex Fridman")
    parser.add_argument("--avatar-speaker-alias", action="append", default=None,
                        help="A further speaker label of the avatar's person, matched whole "
                        "(one transcript labels the host \"Lex\"); repeatable.")
    parser.add_argument("--corpus-name", default="lex_fridman")
    parser.add_argument("--maximum-episodes", type=int, default=None)
    parser.add_argument("--request-delay-seconds", type=float, default=1.0)
    parser.add_argument("--development-share", type=float, default=0.15)
    parser.add_argument("--test-share", type=float, default=0.15)
    parser.add_argument("--refresh-listings", action="store_true",
                        help="Fetch the index page and the sitemap again.")
    return parser.parse_args()


async def fetch_page_once(
    url: str, pages_directory: str, *, request_delay_seconds: float, refresh: bool = False
) -> str:
    """Return a page from disk, fetching the page only when the disk has no copy."""
    page_path = os.path.join(
        pages_directory, hashlib.sha256(url.encode("utf-8")).hexdigest()[:24] + ".html"
    )
    if os.path.exists(page_path) and not refresh:
        with open(page_path, encoding="utf-8") as page_file:
            return page_file.read()
    page_text = await _fetch_text(url)
    with open(page_path, "w", encoding="utf-8") as page_file:
        page_file.write(page_text)
    await asyncio.sleep(request_delay_seconds)
    return page_text


async def build_corpus(arguments: argparse.Namespace) -> int:
    corpus_directory = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__), "..", "data", "conversation_corpus", arguments.corpus_name
        )
    )
    pages_directory = os.path.join(corpus_directory, "pages")
    os.makedirs(pages_directory, exist_ok=True)

    index_html = await fetch_page_once(
        INDEX_URL,
        pages_directory,
        request_delay_seconds=arguments.request_delay_seconds,
        refresh=arguments.refresh_listings,
    )
    sitemap_xml = await fetch_page_once(
        SITEMAP_URL,
        pages_directory,
        request_delay_seconds=arguments.request_delay_seconds,
        refresh=arguments.refresh_listings,
    )
    listed_episodes = [
        episode
        for episode in list_lex_fridman_transcript_episodes(index_html)
        if episode.transcript_url
    ]
    listed_transcript_urls = {
        str(episode.transcript_url).rstrip("/") for episode in listed_episodes
    }
    sitemap_only_urls = [
        transcript_url
        for transcript_url in transcript_urls_in_sitemap(sitemap_xml)
        if transcript_url.rstrip("/") not in listed_transcript_urls
    ]
    published_episodes: List[PublishedEpisode] = listed_episodes + [
        PublishedEpisode(
            video_id=None,
            title="",
            guest_name="",
            transcript_url=transcript_url,
            listing_position=None,
        )
        for transcript_url in sitemap_only_urls
    ]
    print(
        f"Transcripts listed on the index page: {len(listed_episodes)}; "
        f"named only in the sitemap: {len(sitemap_only_urls)}"
    )
    if arguments.maximum_episodes is not None:
        published_episodes = published_episodes[: arguments.maximum_episodes]

    episodes: List[ConversationEpisode] = []
    skipped: List[str] = []
    for published_episode in published_episodes:
        transcript_url = str(published_episode.transcript_url)
        try:
            page_html = await fetch_page_once(
                transcript_url,
                pages_directory,
                request_delay_seconds=arguments.request_delay_seconds,
            )
        except Exception as fetch_error:  # noqa: BLE001 - one page must not end the build
            skipped.append(f"{transcript_url}: fetch failed ({fetch_error})")
            continue
        video_id = published_episode.video_id or video_id_of_transcript_page(page_html)
        if not video_id:
            skipped.append(f"{transcript_url}: no YouTube video id on the page")
            continue
        segments = parse_lex_fridman_transcript_page(page_html, video_id=video_id)
        episode = build_conversation_episode(
            segments,
            avatar_name=arguments.avatar_name,
            episode_id=video_id,
            title=published_episode.title or title_of_transcript_page(page_html),
            guest_name=published_episode.guest_name,
            transcript_url=transcript_url,
            listing_position=published_episode.listing_position,
            avatar_speaker_aliases=arguments.avatar_speaker_alias or (),
        )
        if episode is None:
            skipped.append(
                f"{transcript_url}: {len(segments)} segments, none spoken by "
                f"{arguments.avatar_name}"
            )
            continue
        episodes.append(episode)

    splits = assign_episode_splits(
        episodes,
        development_share=arguments.development_share,
        test_share=arguments.test_share,
    )
    write_conversation_corpus(
        corpus_directory,
        episodes,
        splits,
        avatar_name=arguments.avatar_name,
        avatar_speaker_aliases=arguments.avatar_speaker_alias or (),
    )
    print(f"Episodes written: {len(episodes)} to {corpus_directory}")
    for split_name in SPLIT_NAMES:
        split_episodes = [
            episode for episode in episodes if episode.episode_id in set(splits[split_name])
        ]
        print(
            f"  {split_name:12s} {len(split_episodes):4d} episodes, "
            f"{sum(1 for episode in split_episodes if episode.kind == 'monologue')} monologues, "
            f"{sum(len(episode.turns) for episode in split_episodes)} turns"
        )
    for skipped_line in skipped:
        print(f"  skipped {skipped_line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(build_corpus(parse_arguments())))
