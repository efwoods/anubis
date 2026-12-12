"""The conversation corpus: episode listing, role conversion, splits, sampling."""

from src.anubis.utils.evaluation.conversation_corpus import (
    DEVELOPMENT_SPLIT,
    DIALOGUE_KIND,
    MONOLOGUE_KIND,
    TEST_SPLIT,
    TRAIN_SPLIT,
    ConversationEpisode,
    ConversationTurn,
    assign_episode_splits,
    build_conversation_episode,
    candidate_replay_contexts,
    episodes_named_in_sources,
    read_conversation_episodes,
    role_converted_turns,
    sample_replay_contexts,
    write_conversation_corpus,
)
from src.anubis.utils.speech.published_transcripts import (
    lex_fridman_transcript_url_for_video,
    list_lex_fridman_transcript_episodes,
    transcript_urls_in_sitemap,
    video_id_of_transcript_page,
)

INDEX_HTML = """
<div class="guest"><div class="vid-title">
<a href="https://www.youtube.com/watch?v=newest00001">Newest title</a></div>
<div class="vid-person">Newest Guest</div>
<div class="vid-materials"><a href="https://www.youtube.com/watch?v=newest00001">Video</a>
- <a href="https://lexfridman.com/newest-transcript">Transcript</a></div></div>
<div class="episode-item"><div class="episode-title">
<a href="https://www.youtube.com/watch?v=newest00001">Newest title</a></div>
<span class="ep-person">Newest Guest</span>
<span class="ep-links"><a href="https://lexfridman.com/newest-transcript">
 Transcript</a></span></div>
<div class="episode-item"><div class="episode-title">
<a href="https://www.youtube.com/watch?v=older000002">Older title</a></div>
<span class="ep-person">Older Guest</span>
<span class="ep-links"><a href="https://lexfridman.com/older-transcript">Transcript</a></span></div>
<div class="episode-item"><div class="episode-title">
<a href="https://www.youtube.com/watch?v=oldest00003">Oldest title</a></div>
<span class="ep-person">Oldest Guest</span>
<span class="ep-links"><a href="https://lexfridman.com/oldest">Episode</a></span></div>
"""


def _dialogue_episode(episode_id: str, listing_position: int | None, exchanges: int = 30):
    turns = []
    for index in range(exchanges):
        turns.append(ConversationTurn(role="user", speaker="Guest", text=f"Guest says thing {index}."))
        turns.append(ConversationTurn(role="assistant", speaker="Lex Fridman", text=f"Why {index}?"))
    return ConversationEpisode(
        episode_id=episode_id,
        title=episode_id,
        guest_name="Guest",
        transcript_url="",
        listing_position=listing_position,
        kind=DIALOGUE_KIND,
        turns=turns,
    )


def test_episode_listing_reads_the_archive_rows_and_keeps_each_episode_once():
    episodes = list_lex_fridman_transcript_episodes(INDEX_HTML)
    assert [episode.video_id for episode in episodes] == [
        "newest00001",
        "older000002",
        "oldest00003",
    ]
    assert episodes[0].guest_name == "Newest Guest"
    assert episodes[1].transcript_url == "https://lexfridman.com/older-transcript"
    assert episodes[2].transcript_url is None
    assert [episode.listing_position for episode in episodes] == [0, 1, 2]


def test_transcript_lookup_finds_an_episode_listed_only_in_the_archive_rows():
    assert (
        lex_fridman_transcript_url_for_video(INDEX_HTML, video_id="older000002")
        == "https://lexfridman.com/older-transcript"
    )
    assert lex_fridman_transcript_url_for_video(INDEX_HTML, video_id="oldest00003") is None
    assert lex_fridman_transcript_url_for_video(INDEX_HTML, video_id="unknown0000") is None


def test_sitemap_transcripts_and_video_id_of_a_transcript_page():
    sitemap = (
        "<loc>https://lexfridman.com/a-transcript/</loc><loc>https://lexfridman.com/a</loc>"
        "<loc>https://lexfridman.com/b-transcript</loc>"
    )
    assert transcript_urls_in_sitemap(sitemap) == [
        "https://lexfridman.com/a-transcript",
        "https://lexfridman.com/b-transcript",
    ]
    page = (
        '<div class="ts-segment"><span class="ts-timestamp">'
        '<a href="https://youtube.com/watch?v=abcdefghijk&t=5">(00:00:05)</a></span></div>'
    )
    assert video_id_of_transcript_page(page) == "abcdefghijk"
    assert video_id_of_transcript_page("<p>no segments</p>") is None


def test_role_conversion_merges_consecutive_segments_of_one_role():
    segments = [
        {"speaker": "Lex Fridman", "text": "Welcome.", "start": 0},
        {"speaker": "Lex Fridman", "text": "First question?", "start": 4},
        {"speaker": "Guest One", "text": "An answer.", "start": 9},
        {"speaker": "Guest Two", "text": "Another answer.", "start": 15},
        {"speaker": "Lex Fridman", "text": "", "start": 20},
        {"speaker": "lex  fridman", "text": "Right.", "start": 21},
    ]
    turns = role_converted_turns(segments, avatar_name="Lex Fridman")
    assert [(turn.role, turn.text) for turn in turns] == [
        ("assistant", "Welcome.\nFirst question?"),
        ("user", "An answer.\nAnother answer."),
        ("assistant", "Right."),
    ]
    assert turns[1].speaker == "Guest One"


def test_an_episode_without_the_avatar_is_refused_and_a_solo_episode_is_a_monologue():
    assert (
        build_conversation_episode(
            [{"speaker": "Somebody", "text": "Words.", "start": 0}],
            avatar_name="Lex Fridman",
            episode_id="x",
            title="",
            guest_name="",
            transcript_url="",
            listing_position=0,
        )
        is None
    )
    solo = build_conversation_episode(
        [{"speaker": "Lex Fridman", "text": "A long reading. " * 20, "start": 0}],
        avatar_name="Lex Fridman",
        episode_id="solo",
        title="",
        guest_name="",
        transcript_url="",
        listing_position=None,
    )
    assert solo is not None and solo.kind == MONOLOGUE_KIND


def test_splits_are_by_age_and_no_episode_is_in_two_splits():
    episodes = [_dialogue_episode(f"episode{index:02d}", index) for index in range(20)]
    monologue = _dialogue_episode("monologue", 0)
    monologue.kind = MONOLOGUE_KIND
    undated = _dialogue_episode("undated", None)
    splits = assign_episode_splits([*episodes, monologue, undated])
    assert splits[TEST_SPLIT] == ["episode00", "episode01", "episode02"]
    assert splits[DEVELOPMENT_SPLIT] == ["episode03", "episode04", "episode05"]
    assert "monologue" in splits[TRAIN_SPLIT] and "undated" in splits[TRAIN_SPLIT]
    all_ids = [episode_id for ids in splits.values() for episode_id in ids]
    assert len(all_ids) == len(set(all_ids)) == 22


def test_candidate_contexts_are_avatar_turns_that_answer_a_guest_turn():
    episode = _dialogue_episode("episode", 0, exchanges=3)
    episode.turns.insert(0, ConversationTurn(role="assistant", speaker="Lex Fridman", text="Intro."))
    contexts = candidate_replay_contexts(episode)
    assert [context.turn_index for context in contexts] == [2, 4, 6]
    episode.turns[1].text = "Yes."
    assert [context.turn_index for context in candidate_replay_contexts(episode)] == [4, 6]


def test_sampling_is_repeatable_and_a_smaller_sample_is_a_subset():
    episodes = [_dialogue_episode(f"episode{index}", index, exchanges=60) for index in range(5)]
    wide = sample_replay_contexts(episodes, count=40, seed=3)
    assert wide == sample_replay_contexts(episodes, count=40, seed=3)
    assert len(wide) == len({context.context_id for context in wide}) == 40
    assert len({context.episode_id for context in wide}) == 5
    assert {context.position for context in wide} == {"opening", "middle", "closing"}
    probe = sample_replay_contexts(episodes, count=10, seed=3)
    assert {context.context_id for context in probe} <= {context.context_id for context in wide}


def test_corpus_round_trip_and_ingested_episode_guard(tmp_path):
    episodes = [_dialogue_episode("aaaaaaaaaaa", 0), _dialogue_episode("bbbbbbbbbbb", 1)]
    splits = {TRAIN_SPLIT: ["bbbbbbbbbbb"], DEVELOPMENT_SPLIT: [], TEST_SPLIT: ["aaaaaaaaaaa"]}
    write_conversation_corpus(str(tmp_path), episodes, splits, avatar_name="Lex Fridman")
    test_episodes = read_conversation_episodes(str(tmp_path), split=TEST_SPLIT)
    assert [episode.episode_id for episode in test_episodes] == ["aaaaaaaaaaa"]
    assert test_episodes[0].turns[1].text == "Why 0?"
    assert len(read_conversation_episodes(str(tmp_path))) == 2
    assert episodes_named_in_sources(
        episodes, ["https://www.youtube.com/watch?v=bbbbbbbbbbb", "notes.txt"]
    ) == ["bbbbbbbbbbb"]


def test_watcher_finds_only_unknown_transcripts_and_keeps_one_split_for_each_episode(tmp_path):
    import importlib.util
    import os

    script_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "scripts", "watch_published_episodes.py"
    )
    specification = importlib.util.spec_from_file_location("watch_published_episodes", script_path)
    watcher = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(watcher)

    sitemap = "<loc>https://lexfridman.com/solo-transcript</loc>"
    unknown = watcher.unknown_published_episodes(
        INDEX_HTML, sitemap, {"https://lexfridman.com/older-transcript"}
    )
    assert [episode.transcript_url for episode in unknown] == [
        "https://lexfridman.com/newest-transcript",
        "https://lexfridman.com/solo-transcript",
    ]

    known = _dialogue_episode("bbbbbbbbbbb", 1)
    write_conversation_corpus(
        str(tmp_path), [known],
        {TRAIN_SPLIT: ["bbbbbbbbbbb"], DEVELOPMENT_SPLIT: [], TEST_SPLIT: []},
        avatar_name="Lex Fridman",
    )
    new_episode = _dialogue_episode("ccccccccccc", 0)
    watcher.add_episode_to_manifest(str(tmp_path), new_episode, split=TEST_SPLIT)
    assert [e.episode_id for e in read_conversation_episodes(str(tmp_path), split=TEST_SPLIT)] == [
        "ccccccccccc"]
    watcher.add_episode_to_manifest(str(tmp_path), new_episode, split=TRAIN_SPLIT)
    assert read_conversation_episodes(str(tmp_path), split=TEST_SPLIT) == []
    assert [e.episode_id for e in read_conversation_episodes(str(tmp_path), split=TRAIN_SPLIT)] == [
        "ccccccccccc", "bbbbbbbbbbb"]


def test_an_alias_labels_the_host_only_when_the_alias_is_the_whole_speaker_label():
    from src.anubis.utils.evaluation.conversation_corpus import role_converted_turns

    segments = [
        {"speaker": "Lex", "text": "What is a compiler?"},
        {"speaker": "Lex Luthor", "text": "A compiler translates."},
    ]
    without_alias = role_converted_turns(segments, avatar_name="Lex Fridman")
    with_alias = role_converted_turns(
        segments, avatar_name="Lex Fridman", avatar_speaker_aliases=["lex"]
    )
    assert [turn.role for turn in without_alias] == ["user"]
    assert [turn.role for turn in with_alias] == ["assistant", "user"]
