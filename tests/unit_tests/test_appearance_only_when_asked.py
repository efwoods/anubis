"""The avatar prompt tells the avatar to describe the avatar's own appearance only when asked."""

from src.anubis.utils.prompts import system_prompts


def _prompt_texts_holding(marker: str) -> list[str]:
    return [
        value
        for value in vars(system_prompts).values()
        if isinstance(value, str) and marker in value
    ]


def test_the_avatar_prompt_carries_the_appearance_rule():
    prompts_with_rule = _prompt_texts_holding("When to describe your own appearance")
    assert prompts_with_rule, "no prompt carries the appearance rule"
    for prompt_text in prompts_with_rule:
        assert "ONLY when the user's most recent message explicitly asks" in prompt_text
        assert '"tell me about yourself"' in prompt_text
        assert "leave your appearance out of the answer entirely" in prompt_text


def test_the_appearance_rule_sits_in_the_prompt_that_carries_the_identity_rules():
    prompts_with_identity_rules = _prompt_texts_holding("How to use IDENTITY FACTS")
    assert prompts_with_identity_rules
    for prompt_text in prompts_with_identity_rules:
        assert "When to describe your own appearance" in prompt_text
