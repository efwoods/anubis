"""Behaviour metrics, the paired comparison, and the replay prompt edits."""

import asyncio

from src.anubis.utils.evaluation.conversation_behaviour import (
    ConversationActBatch,
    ConversationActLabel,
    ScoredTurn,
    act_labelling_human_message,
    act_labelling_item,
    compare_runs,
    ends_with_question,
    floor_act_agreement,
    jensen_shannon_divergence,
    labels_by_item_number,
    most_frequent_act_by_partner_turn_type,
    paired_bootstrap_difference,
    partner_turn_type,
    render_behaviour_report,
    summarize_scored_turns,
)
from src.anubis.utils.evaluation.conversation_corpus import (
    ConversationEpisode,
    ConversationTurn,
    ReplayContext,
)
from src.anubis.utils.evaluation.conversation_replay import (
    PromptVariant,
    append_role_section,
    label_conversation_acts,
    parse_prompt_variant,
    replace_section,
    replay_history,
    replay_request_messages,
    replay_system_parts,
)
from src.anubis.utils.evaluation.evaluation_call_cache import EvaluationCallCache

PROMPT = (
    "<INSTRUCTIONS>\nSpeak plainly.\n</INSTRUCTIONS>\n<STYLE>\nShort sentences.\n</STYLE>\n"
    "\n<ROLE>\n=== YOUR NAME ===\nLex Fridman\n\n=== DIRECT QUOTES ===\nquote one\nquote two\n\n"
    "=== CURRENT USER NAME ===\nEvan\n\n=== CURRENT USER ===\nan administrator\n\n"
    "System Time: 2026-12-11T10:00:00\n</ROLE>\n"
)


def _turn(context_id, real_act, generated_act, real_text="Why?", generated_text="Why is that?",
          sample_index=0, turn_type="short_statement"):
    return ScoredTurn(
        context_id=context_id,
        sample_index=sample_index,
        position="middle",
        partner_turn_type=turn_type,
        real_text=real_text,
        generated_text=generated_text,
        real_act=real_act,
        generated_act=generated_act,
    )


def test_free_features():
    assert ends_with_question("Is that so?”") and not ends_with_question("Why? Because.")
    assert partner_turn_type("What do you think?") == "question"
    assert partner_turn_type("word " * 130) == "long_statement"
    assert partner_turn_type("A short reply.") == "short_statement"


def test_divergence_is_zero_for_equal_distributions_and_one_for_disjoint_distributions():
    assert jensen_shannon_divergence({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}) == 0.0
    assert abs(jensen_shannon_divergence({"a": 1.0}, {"b": 1.0}) - 1.0) < 1e-9
    assert jensen_shannon_divergence({}, {"a": 1.0}) is None


def test_summary_counts_agreement_confusions_length_and_sample_variance():
    turns = [
        _turn("e:1", "follow_up_question", "follow_up_question"),
        _turn("e:2", "backchannel", "personal_statement", real_text="Yeah.",
              generated_text="word " * 60),
        _turn("e:3", "follow_up_question", "follow_up_question", sample_index=0),
        _turn("e:3", "follow_up_question", "challenge", sample_index=1),
        _turn("e:4", None, "challenge"),
    ]
    summary = summarize_scored_turns(turns)
    assert summary["position_count"] == 4 and summary["labelled_turn_count"] == 4
    assert summary["act_agreement"] == 0.5
    assert summary["confusion_matrix"]["backchannel"] == {"personal_statement": 1}
    assert summary["real_question_rate"] == 0.8
    assert summary["sample_consistency"]["positions_with_several_samples"] == 1
    assert summary["sample_consistency"]["modal_act_share"] == 0.5
    assert summary["sample_consistency"]["any_sample_match"] == 1.0
    assert summary["mean_absolute_length_log_ratio"] > 0.5


def test_floor_is_the_most_frequent_train_act_after_each_partner_turn_type():
    most_frequent = most_frequent_act_by_partner_turn_type(
        [("question", "personal_statement"), ("question", "personal_statement"),
         ("question", "humor"), ("short_statement", "follow_up_question")]
    )
    assert most_frequent == {"question": "personal_statement",
                             "short_statement": "follow_up_question"}
    turns = [_turn("e:1", "follow_up_question", "humor"),
             _turn("e:2", "backchannel", "humor"),
             _turn("e:2", "backchannel", "humor", sample_index=1)]
    assert floor_act_agreement(turns, most_frequent) == 0.5


def test_paired_bootstrap_separates_a_real_difference_from_no_difference():
    first = {f"e:{index}": 0.0 for index in range(40)}
    better = {f"e:{index}": 1.0 if index % 4 else 0.0 for index in range(40)}
    result = paired_bootstrap_difference(first, better)
    assert result["shared_position_count"] == 40 and result["significant"]
    assert abs(result["mean_difference"] - 0.75) < 1e-9
    same = paired_bootstrap_difference(better, dict(better))
    assert same["mean_difference"] == 0.0 and not same["significant"]
    assert paired_bootstrap_difference(first, {"other": 1.0}) == {"shared_position_count": 0}


def test_report_renders_with_a_comparison():
    turns = [_turn("e:1", "follow_up_question", "follow_up_question"),
             _turn("e:2", "backchannel", "personal_statement")]
    summary = {
        "avatar_name": "Lex Fridman", "variant": "avatar", "run_label": "run", "split": "development",
        "model": "model", "metrics": summarize_scored_turns(turns), "floor_act_agreement": 0.5,
        "ledger": {"spent_usd": 0.01, "budget_usd": 5.0, "paid_call_count": 2,
                   "cached_call_count": 0, "saved_by_cache_usd": 0.0},
        "compared_with": "earlier", "comparison": compare_runs(turns, turns),
    }
    report = render_behaviour_report(summary)
    assert "Act agreement with the real turn | 0.500" in report
    assert "1 × real `backchannel` → generated `personal_statement`" in report
    assert "Paired comparison with `earlier`" in report


def test_section_edits():
    dropped = replace_section(PROMPT, "DIRECT QUOTES", "")
    assert "quote one" not in dropped and "=== DIRECT QUOTES ===" in dropped
    assert "=== CURRENT USER NAME ===\nEvan" in dropped
    assert "Short sentences." not in replace_section(PROMPT, "STYLE", "")
    assert replace_section(PROMPT, "NO SUCH SECTION", "x") == PROMPT
    appended = append_role_section(PROMPT, "NEW SECTION", "body")
    assert appended.index("=== NEW SECTION ===") < appended.index("System Time:")


def test_replay_prompt_neutralizes_the_account_and_applies_the_variant():
    offset = PROMPT.index("\n<ROLE>\n")
    variant = PromptVariant(
        name="trial", dropped_sections=("DIRECT QUOTES",),
        appended_role_sections={"HOW YOU CARRY A CONVERSATION": "Ask short questions."},
    )
    fixed_part, per_turn_part = replay_system_parts(
        PROMPT, offset, variant=variant, avatar_name="Lex Fridman", guest_name="Terence Tao"
    )
    assert fixed_part == PROMPT[:offset]
    assert "an administrator" not in per_turn_part and "quote one" not in per_turn_part
    assert "=== CURRENT USER NAME ===\nTerence Tao" in per_turn_part
    assert "System Time: 2026-01-01T12:00:00+00:00" in per_turn_part
    assert "=== CURRENT SITUATION ===" in per_turn_part and "Terence Tao" in per_turn_part
    assert "Ask short questions." in per_turn_part
    again = replay_system_parts(
        PROMPT.replace("10:00:00", "11:30:00"), offset, variant=variant,
        avatar_name="Lex Fridman", guest_name="Terence Tao",
    )
    assert again == (fixed_part, per_turn_part)
    base_fixed, base_per_turn = replay_system_parts(
        PROMPT, offset, variant=parse_prompt_variant("base_model"),
        avatar_name="Lex Fridman", guest_name="",
    )
    assert base_per_turn == "" and "quote one" not in base_fixed and "a guest" in base_fixed


def test_variant_parsing():
    assert parse_prompt_variant("avatar").uses_avatar_prompt
    variant = parse_prompt_variant("drop:DIRECT QUOTES, STYLE")
    assert variant.dropped_sections == ("DIRECT QUOTES", "STYLE")
    assert variant.name == "drop_direct_quotes_and_style"


def test_replay_messages_put_the_per_turn_text_ahead_of_the_newest_guest_turn():
    turns = [ConversationTurn(role="user" if index % 2 else "assistant", speaker="s",
                              text=f"turn {index} " + "x" * 3000) for index in range(8)]
    episode = ConversationEpisode(episode_id="e", title="", guest_name="G", transcript_url="",
                                  listing_position=0, kind="dialogue", turns=turns)
    history = replay_history(episode, ReplayContext("e", 6, "middle"), maximum_context_turns=4)
    assert [turn["role"] for turn in history] == ["assistant", "user", "assistant", "user"]
    assert len(history[0]["content"]) < 1600 < len(history[-1]["content"])
    messages = replay_request_messages("FIXED", "PER TURN", history)
    assert [message["role"] for message in messages] == [
        "system", "assistant", "user", "assistant", "system", "user"]
    assert messages[-2]["content"] == "PER TURN"
    assert [message["role"] for message in replay_request_messages("FIXED", "", history)][-2] == (
        "assistant")


class _FakeLabellingModel:
    def __init__(self):
        self.batches = []

    async def ainvoke(self, messages, config=None):
        item_count = messages[1][1].count("<ITEM ")
        self.batches.append(item_count)
        labels = [ConversationActLabel(item_number=number, conversation_act="backchannel")
                  for number in range(1, item_count + 1)]
        return {"parsed": ConversationActBatch(labels=labels), "raw": None}


def test_labelling_pays_for_each_distinct_turn_once(tmp_path):
    items = [act_labelling_item("partner", f"host {index}") for index in range(5)]
    items.append(items[0])
    assert act_labelling_human_message(items[:2]).count("<HOST_TURN>") == 2
    assert labels_by_item_number(
        ConversationActBatch(labels=[ConversationActLabel(item_number=2, conversation_act="humor")]), 2
    ) == [None, "humor"]

    class _Context:
        classification_model = "labeller"

    async def scenario():
        cache = EvaluationCallCache(str(tmp_path / "cache.sqlite"), budget_usd=1.0)
        model = _FakeLabellingModel()
        first = await label_conversation_acts(items, cache=cache, labelling_model=model,
                                              model_name="labeller", context=_Context(), batch_size=3)
        second = await label_conversation_acts(items, cache=cache, labelling_model=model,
                                               model_name="labeller", context=_Context(), batch_size=3)
        return first, second, model.batches

    first, second, batches = asyncio.run(scenario())
    assert first == second == ["backchannel"] * 6
    assert sorted(batches) == [2, 3]


def test_behaviour_profile_counts_habits_and_renders_named_subjects():
    from src.anubis.utils.evaluation.conversation_behaviour_profile import (
        LabelledRealTurn,
        build_behaviour_profile,
        render_behaviour_profile,
    )

    turns = (
        [LabelledRealTurn("long_statement", "follow_up_question", "Why did that happen to you?")] * 6
        + [LabelledRealTurn("long_statement", "backchannel", "Yeah.")] * 4
        + [LabelledRealTurn("question", "personal_statement", "I think so. " * 10)] * 10
    )
    profile = build_behaviour_profile(turns)
    assert profile["turn_count"] == 20 and profile["question_rate"] == 0.3
    assert profile["share_of_turns_of_five_words_or_fewer"] == 0.2
    assert profile["act_shares_by_partner_turn_type"]["long_statement"] == {
        "follow_up_question": 0.6, "backchannel": 0.4}
    section = render_behaviour_profile(profile, person_name="Lex Fridman")
    assert "about 3 of every 10 turns of Lex Fridman end in a question" in section
    assert "After a long statement of the conversation partner — about 6 of every 10 turns" in section
    assert render_behaviour_profile(build_behaviour_profile([]), person_name="Lex Fridman") == ""
    base_fixed, _ = replay_system_parts(
        PROMPT, 10, avatar_name="Lex Fridman", guest_name="G",
        variant=PromptVariant(name="b", uses_avatar_prompt=False,
                              appended_role_sections={"HOW YOU CARRY A CONVERSATION": section}),
    )
    assert "=== HOW YOU CARRY A CONVERSATION ===" in base_fixed


def test_stored_behaviour_section_is_read_only_when_the_flag_is_on():
    from types import SimpleNamespace

    from src.anubis.utils.evaluation.conversation_behaviour_profile import (
        read_conversation_behaviour_section,
        write_conversation_behaviour_profile,
    )

    class _Store:
        def __init__(self):
            self.items = {}
            self.index_arguments = []

        async def aput(self, namespace, key, value, index=None):
            self.items[(namespace, key)] = SimpleNamespace(value=value)
            self.index_arguments.append(index)

        async def aget(self, namespace, key):
            return self.items.get((namespace, key))

    async def scenario():
        store = _Store()
        on = SimpleNamespace(conversation_behaviour_profile_enabled="TRUE")
        off = SimpleNamespace(conversation_behaviour_profile_enabled="FALSE")
        before = await read_conversation_behaviour_section(store, "creator-a", "avatar-a", on)
        await write_conversation_behaviour_profile(
            store, "creator-a", "avatar-a", profile={"turn_count": 3}, section_text="Short turns."
        )
        return (
            before,
            await read_conversation_behaviour_section(store, "creator-a", "avatar-a", on),
            await read_conversation_behaviour_section(store, "creator-a", "avatar-a", off),
            await read_conversation_behaviour_section(store, "creator-a", "avatar-b", on),
            store.index_arguments,
        )

    before, enabled, disabled, other_avatar, index_arguments = asyncio.run(scenario())
    assert before == "" and enabled == "Short turns." and disabled == "" and other_avatar == ""
    assert index_arguments == [False]


def test_the_template_carries_the_conversation_behaviour_section():
    from src.anubis.utils.prompts.system_prompts import IDENTITY_SYSTEM_PROMPT_TEMPLATE

    template_text = str(IDENTITY_SYSTEM_PROMPT_TEMPLATE)
    assert "=== HOW YOU CARRY A CONVERSATION ===" in template_text
    assert "conversation_behaviour" in template_text


def test_optimisation_keeps_a_proposal_only_for_a_gain_with_no_measured_loss():
    import importlib.util
    import os

    script_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "scripts", "optimize_conversation_prompt.py"
    )
    specification = importlib.util.spec_from_file_location(
        "optimize_conversation_prompt", script_path
    )
    optimizer = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(optimizer)

    def measured(mean_difference, significant=True):
        return {
            "shared_position_count": 80,
            "mean_difference": mean_difference,
            "significant": significant,
        }

    shorter = {"absolute_length_log_ratio": measured(-0.3)}
    shorter_and_more_questions = {**shorter, "question_match": measured(-0.2)}
    inside_the_noise = {"act_match": measured(0.05, significant=False)}
    assert optimizer.proposal_is_an_improvement(shorter)
    assert not optimizer.proposal_is_an_improvement(shorter_and_more_questions)
    assert not optimizer.proposal_is_an_improvement(inside_the_noise)
    assert optimizer.significant_changes(shorter_and_more_questions) == {
        "improved": ["absolute_length_log_ratio"],
        "worsened": ["question_match"],
    }
