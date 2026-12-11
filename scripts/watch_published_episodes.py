#!/usr/bin/env python
"""Score each newly published episode before the avatar learns from the episode.

A newly published transcript is, for one moment, a test set nobody has seen:
the avatar has not ingested the episode and no prompt was tuned against the
episode. The watcher uses that moment:

1. Read the index page and the sitemap again and find the transcripts the
   corpus does not hold.
2. Add each new episode to the corpus, in the ``test`` split.
3. Score the avatar on the new episode alone and append the scores to
   ``data/evaluations/<assistant_id>/drift.jsonl``. The file is the time
   series that shows whether the avatar drifts from the person as the person
   changes.
4. With ``--ingest``: upload the episode to the avatar through
   ``POST /update_avatar_identity_with_media`` and move the episode to the
   ``train`` split, so the evaluation never again scores an episode the
   avatar has ingested.

Meant for a daily cron on the development machine (content subscriptions
serve personal avatars only and refuse the channel of a public figure):

    docker exec -e EVALUATION_API_KEY=... anubis-langgraph-api-dev-1 python \\
        scripts/watch_published_episodes.py --assistant-id <id> --ingest

After an ingest, re-derive the behaviour profile with
``scripts/build_conversation_behaviour_profile.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from typing import Any, Dict, List

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

REPOSITORY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, REPOSITORY_ROOT)

import build_conversation_corpus as corpus_build  # noqa: E402
import evaluate_conversation_behaviour as evaluation  # noqa: E402

from src.anubis.utils.evaluation.conversation_corpus import (  # noqa: E402
    DIALOGUE_KIND,
    TEST_SPLIT,
    TRAIN_SPLIT,
    ConversationEpisode,
    build_conversation_episode,
    episode_to_record,
    read_split_manifest,
    word_count,
)
from src.anubis.utils.speech.published_transcripts import (  # noqa: E402
    PublishedEpisode,
    list_lex_fridman_transcript_episodes,
    parse_lex_fridman_transcript_page,
    title_of_transcript_page,
    transcript_urls_in_sitemap,
    video_id_of_transcript_page,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--assistant-id", required=True)
    parser.add_argument("--corpus-name", default="lex_fridman")
    parser.add_argument("--contexts", type=int, default=60)
    parser.add_argument("--budget-usd", type=float, default=1.0)
    parser.add_argument("--prompt-variant", default="avatar")
    parser.add_argument("--maximum-new-episodes", type=int, default=3)
    parser.add_argument("--ingest", action="store_true",
                        help="Upload each scored episode to the avatar and move the episode to train.")
    parser.add_argument("--api-base-url",
                        default=os.environ.get("EVALUATION_API_BASE_URL", "http://localhost:9600"))
    parser.add_argument("--api-key", default=os.environ.get("EVALUATION_API_KEY"))
    parser.add_argument("--request-delay-seconds", type=float, default=1.0)
    return parser.parse_args()


def unknown_published_episodes(
    index_html: str, sitemap_xml: str, known_transcript_urls: set[str]
) -> List[PublishedEpisode]:
    """The published transcripts the corpus does not hold, newest first."""
    listed = [
        episode
        for episode in list_lex_fridman_transcript_episodes(index_html)
        if episode.transcript_url
    ]
    listed_urls = {str(episode.transcript_url).rstrip("/") for episode in listed}
    sitemap_only = [
        PublishedEpisode(
            video_id=None, title="", guest_name="", transcript_url=url, listing_position=None
        )
        for url in transcript_urls_in_sitemap(sitemap_xml)
        if url.rstrip("/") not in listed_urls
    ]
    return [
        episode
        for episode in [*listed, *sitemap_only]
        if str(episode.transcript_url).rstrip("/") not in known_transcript_urls
    ]


def add_episode_to_manifest(
    corpus_directory: str, episode: ConversationEpisode, *, split: str
) -> None:
    """Write the episode file and list the episode in exactly one split."""
    with open(
        os.path.join(corpus_directory, "episodes", f"{episode.episode_id}.json"),
        "w",
        encoding="utf-8",
    ) as episode_file:
        json.dump(episode_to_record(episode), episode_file, ensure_ascii=False, indent=1)
    manifest = read_split_manifest(corpus_directory)
    for split_name, episode_ids in manifest["splits"].items():
        manifest["splits"][split_name] = [
            episode_id for episode_id in episode_ids if episode_id != episode.episode_id
        ]
    manifest["splits"].setdefault(split, []).insert(0, episode.episode_id)
    manifest["episodes"] = [
        record for record in manifest["episodes"] if record["episode_id"] != episode.episode_id
    ]
    manifest["episodes"].insert(
        0,
        {
            "episode_id": episode.episode_id,
            "title": episode.title,
            "guest_name": episode.guest_name,
            "kind": episode.kind,
            "listing_position": episode.listing_position,
            "turn_count": len(episode.turns),
            "avatar_turn_count": sum(1 for turn in episode.turns if turn.role == "assistant"),
            "word_count": sum(word_count(turn.text) for turn in episode.turns),
        },
    )
    manifest["episode_count"] = len(manifest["episodes"])
    with open(
        os.path.join(corpus_directory, "split_manifest.json"), "w", encoding="utf-8"
    ) as manifest_file:
        json.dump(manifest, manifest_file, ensure_ascii=False, indent=1)


async def upload_episode(arguments: argparse.Namespace, episode: ConversationEpisode) -> Dict[str, Any]:
    import httpx

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{arguments.api_base_url}/update_avatar_identity_with_media",
            headers={"API-KEY": arguments.api_key},
            data={"assistant_id": arguments.assistant_id, "url": episode.source_url},
        )
        response.raise_for_status()
        started: Dict[str, Any] = response.json()
    return started


async def watch(arguments: argparse.Namespace) -> int:
    if arguments.ingest and not arguments.api_key:
        raise SystemExit("--ingest needs --api-key or EVALUATION_API_KEY.")
    corpus_directory = os.path.join(
        REPOSITORY_ROOT, "data", "conversation_corpus", arguments.corpus_name
    )
    pages_directory = os.path.join(corpus_directory, "pages")
    manifest = read_split_manifest(corpus_directory)
    known_urls = set()
    for record in manifest["episodes"]:
        with open(
            os.path.join(corpus_directory, "episodes", f"{record['episode_id']}.json"),
            encoding="utf-8",
        ) as episode_file:
            known_urls.add(str(json.load(episode_file).get("transcript_url") or "").rstrip("/"))
    known_urls |= {url.rstrip("/") for url in manifest.get("skipped_transcript_urls", [])}

    index_html = await corpus_build.fetch_page_once(
        corpus_build.INDEX_URL, pages_directory,
        request_delay_seconds=arguments.request_delay_seconds, refresh=True,
    )
    sitemap_xml = await corpus_build.fetch_page_once(
        corpus_build.SITEMAP_URL, pages_directory,
        request_delay_seconds=arguments.request_delay_seconds, refresh=True,
    )
    new_published = unknown_published_episodes(index_html, sitemap_xml, known_urls)
    print(f"Published transcripts the corpus does not hold: {len(new_published)}")
    drift_path = os.path.join(
        REPOSITORY_ROOT, "data", "evaluations", arguments.assistant_id, "drift.jsonl"
    )
    for published in new_published[: arguments.maximum_new_episodes]:
        transcript_url = str(published.transcript_url)
        page_html = await corpus_build.fetch_page_once(
            transcript_url, pages_directory,
            request_delay_seconds=arguments.request_delay_seconds,
        )
        video_id = published.video_id or video_id_of_transcript_page(page_html)
        episode = (
            build_conversation_episode(
                parse_lex_fridman_transcript_page(page_html, video_id=video_id),
                avatar_name=manifest["avatar_name"],
                episode_id=video_id,
                title=published.title or title_of_transcript_page(page_html),
                guest_name=published.guest_name,
                transcript_url=transcript_url,
                listing_position=published.listing_position,
                avatar_speaker_aliases=manifest.get("avatar_speaker_aliases") or (),
            )
            if video_id
            else None
        )
        if episode is None:
            print(f"  skipped {transcript_url}: no turn of {manifest['avatar_name']} was parsed")
            # Remember the transcript, so the next watch does not fetch and
            # refuse the same page again.
            current_manifest = read_split_manifest(corpus_directory)
            current_manifest.setdefault("skipped_transcript_urls", []).append(transcript_url)
            with open(
                os.path.join(corpus_directory, "split_manifest.json"), "w", encoding="utf-8"
            ) as manifest_file:
                json.dump(current_manifest, manifest_file, ensure_ascii=False, indent=1)
            continue
        add_episode_to_manifest(corpus_directory, episode, split=TEST_SPLIT)
        print(f"  new episode {episode.episode_id}: {episode.title}")
        if episode.kind == DIALOGUE_KIND:
            summary = await evaluation.run_evaluation(
                evaluation.parse_arguments(
                    [
                        "--assistant-id", arguments.assistant_id,
                        "--corpus-name", arguments.corpus_name,
                        "--split", TEST_SPLIT,
                        "--episode-id", episode.episode_id,
                        "--contexts", str(arguments.contexts),
                        "--probe-contexts", "0",
                        "--prompt-variant", arguments.prompt_variant,
                        "--budget-usd", str(arguments.budget_usd),
                        "--run-label", f"new_episode_{episode.episode_id}",
                    ]
                )
            )
            metrics = summary["metrics"]
            with open(drift_path, "a", encoding="utf-8") as drift_file:
                drift_file.write(
                    json.dumps(
                        {
                            "scored_at": datetime.now(tz=UTC).isoformat(),
                            "episode_id": episode.episode_id,
                            "title": episode.title,
                            "variant": summary["variant"],
                            "model": summary["model"],
                            "store_fingerprint": summary["store_fingerprint"],
                            "position_count": metrics["position_count"],
                            "act_agreement": metrics["act_agreement"],
                            "act_divergence_bits": metrics["act_divergence_bits"],
                            "mean_absolute_length_log_ratio": metrics[
                                "mean_absolute_length_log_ratio"
                            ],
                            "real_question_rate": metrics["real_question_rate"],
                            "generated_question_rate": metrics["generated_question_rate"],
                            "style_distance": summary.get("style_distance"),
                            "spent_usd": summary["ledger"]["spent_usd"],
                        }
                    )
                    + "\n"
                )
        if arguments.ingest:
            started = await upload_episode(arguments, episode)
            add_episode_to_manifest(corpus_directory, episode, split=TRAIN_SPLIT)
            print(f"  ingesting {episode.episode_id}: media job {started.get('job_id')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(watch(parse_arguments())))
