import re
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from src.anubis.utils.prompts.system_prompts import IDENTITY_SYSTEM_PROMPT_TEMPLATE

# A portrait analysis sometimes comes back as a refusal followed by a
# third-person description ("I can't describe this person in the first-person
# voice as if I were them, but here is a neutral description of their
# appearance: He appears to be a young man ..."). Rendered bare, the avatar read
# that description as somebody else's appearance: asked "What do I look like?"
# the avatar described the user with the avatar's own portrait, and asked
# "What do you look like?" the avatar answered that no description of the
# avatar's appearance was available (avatar 47cfdaa2, thread 5ef656fc,
# 2026-10-02). The refusal preamble is dropped up to the colon that introduces
# the description, and the portrait text is labelled as the avatar's own
# appearance whatever grammatical person the portrait text uses.
_PORTRAIT_REFUSAL_PREAMBLE = re.compile(
    r"^\s*(?:sorry,?\s*)?(?:i\s+can(?:'|’)?t|i\s+cannot|i\s+am\s+unable|i(?:'|’)m\s+unable|i(?:'|’)m\s+sorry)"
    r"[^:]{0,300}:\s*",
    re.IGNORECASE,
)

PORTRAIT_APPEARANCE_LABEL = (
    "MY OWN APPEARANCE (read from my portrait; this is how I, the avatar, look, "
    "even where the portrait description says he, she, they, or this person):"
)


def render_identity_document(identity_document: Document) -> str:
    """Return the prompt text of one identity document.

    The portrait document (``metadata["reference_image"]``) is labelled as the
    avatar's own appearance, with any refusal preamble removed; every other
    identity document renders as the document's ``page_content`` unchanged.
    """
    page_content = identity_document.page_content
    metadata = getattr(identity_document, "metadata", None) or {}
    if not metadata.get("reference_image"):
        return page_content
    portrait_description = _PORTRAIT_REFUSAL_PREAMBLE.sub("", page_content, count=1)
    return f"{PORTRAIT_APPEARANCE_LABEL}\n{portrait_description.strip()}"


class DynamicPromptBuilder:
    """Builder for creating prompts with optional components."""

    def __init__(self, base_prompt: str = IDENTITY_SYSTEM_PROMPT_TEMPLATE):
        self.base_prompt = base_prompt

    # Base identity rendering function
    def render_identity_context(self, assistant_context: Dict[str, Any]) -> str:
        """
        Recursively render AI context dictionary into natural language.

        Args:
            assistant_context: Dictionary containing identity metadata

        Returns:
            Formatted string representing the AI's identity
        """
        if not assistant_context:
            return "No specific identity information available."

        def format_dict(d: Dict[str, Any], indent: int = 0) -> str:
            """Recursively format nested dictionaries."""
            lines = []
            prefix = "  " * indent

            for key, value in d.items():
                # Convert key from snake_case to Title Case
                readable_key = key.replace("_", " ").title()

                if isinstance(value, dict):
                    lines.append(f"{prefix}{readable_key}:")
                    lines.append(format_dict(value, indent + 1))
                elif isinstance(value, list):
                    lines.append(f"{prefix}{readable_key}:")
                    for item in value:
                        if isinstance(item, dict):
                            lines.append(format_dict(item, indent + 1))
                        else:
                            lines.append(f"{prefix}  - {item}")
                elif value is not None and value != "":
                    lines.append(f"{prefix}{readable_key}: {value}")

            return "\n".join(lines)

        return format_dict(assistant_context)

    def build_prompt(
        self,
        assistant_name: Optional[str] = None,
        assistant_description: Optional[str] = None,
        assistant_identity: Optional[List[Document]] = None,
        assistant_emotions: Optional[List[Document]] = None,
        # assistant_context: Optional[Dict[str, Any]] = None,
        # user_context: Optional[Dict[str, Any]] = None,
        retrieved_knowledge: Optional[List[Document]] = None,
        retrieved_memories: Optional[List[Document]] = None,
        analyzed_traits: Optional[List[Document]] = None,
        psychological_profile: str | None = None,
        how_you_move: str | None = None,
        conversation_behaviour: str | None = None,
        style_profile_str: Optional[str] = None,
        key_phrases_str: Optional[str] = None,
        direct_quotes: Optional[List[Document]] = None,
        user_name: Optional[str] = None,
        user_description: Optional[str] = None,
        user_identity: Optional[List[Document]] = None,
        user_emotions: Optional[List[Document]] = None,
        system_time: Optional[str] = None,
        user_is_creator: Optional[bool] = False,
        assistant_place: Optional[str] = None,
        assistant_organization_links: Optional[str] = None,
        user_engagement: str | None = None,
        user_feedback_messages: str | None = None,
        positively_rated_messages: str | None = None,
        negatively_rated_messages: str | None = None,
        current_conversation_sentiment: str | None = None,
        conversation_sentiment_history: str | None = None,
        what_feels_real: str | None = None,
        user_preferences: str | None = None,
        user_address_preferences: str | None = None,
    ) -> ChatPromptTemplate:
        """
        Build a ChatPromptTemplate with optional components.

        Args:
            assistant_context: Dictionary of AI identity metadata
            user_context: Information about current user
            retrieved_knowledge: Retrieved document context
            system_time: Current timestamp
            temporary_message: Optional temporary instruction/context

        Returns:
            ChatPromptTemplate ready for invocation
        """

        # Render Assistant Name:
        if assistant_name is None or assistant_name == "":
            # assistant_name = "You don't know your name."
            assistant_name = ""

        # Render Assistant Identity
        if assistant_identity is None or len(assistant_identity) == 0:
            if assistant_description is None:
                # assistant_identity_str = "You don't have any information about identity."
                assistant_identity_str = ""
            else:
                assistant_identity_str = assistant_description
        else:
            # assistant_identity_distinct = list(set(assistant_identity))

            assistant_identity_str = "\n\n".join(
                [render_identity_document(doc) for doc in assistant_identity]
            )
            if assistant_description is not None:
                assistant_identity_str = (
                    assistant_description + "\n\n" + assistant_identity_str
                )

        if direct_quotes is not None and len(direct_quotes) != 0:
            direct_quotes_str = "\n\n".join([doc.page_content for doc in direct_quotes])
        else:
            direct_quotes_str = ""

        # Render AI context
        # assistant_context_str = self.render_identity_context(assistant_context or {})

        if user_name is None or user_name == "":
            user_name = ""

        if user_identity is None or len(user_identity) == 0:
            if user_description is None:
                # user_identity_str = "You don't have any information about identity of the person or people you are communicating with."
                user_identity_str = ""
            else:
                user_identity_str = user_description
        else:
            user_identity_str = "\n\n".join([doc.page_content for doc in user_identity])
            if user_description is not None:
                user_identity_str = user_description + "\n\n" + user_identity_str

        # Build user context
        # user_context_str = user_context or "User identity unknown."

        # Build retrieved knowledge
        if retrieved_knowledge is not None and len(retrieved_knowledge) != 0:
            retrieved_knowledge_str = "\n\n".join(
                [doc.page_content for doc in retrieved_knowledge]
            )
        else:
            # retrieved_knowledge_str = "No additional documents retrieved."
            retrieved_knowledge_str = ""

        # Build retrieved memories (associated memories given the conversation)
        if retrieved_memories is None:
            # retrieved_memories_str = "No additional memories retrieved."
            retrieved_memories_str = ""
        else:
            retrieved_memories_str = "\n\n".join(
                [doc.page_content for doc in retrieved_memories]
            )

        # Build analyzed latent traits (analysis namespace findings relevant to
        # the current conversation: beliefs, emotions/triggers, relationships,
        # OCEAN, etc.)
        if analyzed_traits is None or len(analyzed_traits) == 0:
            analyzed_traits_str = ""
        else:
            analyzed_traits_str = "\n\n".join(
                [doc.page_content for doc in analyzed_traits]
            )

        if assistant_emotions is None:
            assistant_emotions_str = ""
        elif isinstance(assistant_emotions, str):
            # The avatar's live emotional state arrives already rendered as prose
            # (see psycho/current_emotion.py: render_current_emotion).
            assistant_emotions_str = assistant_emotions
        else:
            assistant_emotions_str = "\n\n".join(
                [doc.page_content for doc in assistant_emotions]
            )

        if user_emotions is None:
            # user_emotions_str = "Unaware of the current emotions of the person or people you are addressing."
            user_emotions_str = ""
        elif isinstance(user_emotions, str):
            # The immediate Go Emotions reading of the user's latest message
            # arrives already rendered as prose (see learning/sentiment.py).
            user_emotions_str = user_emotions
        else:
            user_emotions_str = "\n\n".join(
                [doc.page_content for doc in user_emotions]
            )

        # Continuous-learning sections: every one is plain prose already
        # rendered by ``retrieve_learning_sections``; an empty section is empty.

        # Signature key phrases (the avatar's auto-discovered characteristic
        # phrasings). Injected as its own section; empty string when none exist.
        if key_phrases_str is None:
            key_phrases_str = ""

        # Build system time
        if system_time is None:
            system_time = "Time information unavailable."


        # Edit system prompt for learning information depending on whether the user is the creator or not:
        if user_is_creator:
            from src.anubis.utils.prompts.learn_information_user_creator_vs_public_prompt import LEARN_INFORMATION_CREATOR
            learn_information_prompt_str = LEARN_INFORMATION_CREATOR
        else:
            from src.anubis.utils.prompts.learn_information_user_creator_vs_public_prompt import LEARN_INFORMATION_PUBLIC
            learn_information_prompt_str = LEARN_INFORMATION_PUBLIC

        # Create the prompt template
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", self.base_prompt),
            ]
        )

        # Mapping of the variables to the values for injection into the system prompt template
        prompt_vars = {
            "assistant_name": assistant_name,
            "assistant_identity": assistant_identity_str,
            "assistant_emotions": assistant_emotions_str,
            "retrieved_knowledge": retrieved_knowledge_str,
            "retrieved_memories": retrieved_memories_str,
            "analyzed_traits": analyzed_traits_str,
            "psychological_profile": psychological_profile or "",
            "how_you_move": how_you_move or "",
            "conversation_behaviour": conversation_behaviour or "",
            "assistant_place": assistant_place or "",
            "assistant_organization_links": assistant_organization_links or "",
            "style_profile_str": style_profile_str,
            "key_phrases_str": key_phrases_str,
            "direct_quotes": direct_quotes_str,
            "user_name": user_name,
            "user_identity": user_identity_str,
            "user_emotions": user_emotions_str,
            "user_engagement": user_engagement or "",
            "user_feedback_messages": user_feedback_messages or "",
            "positively_rated_messages": positively_rated_messages or "",
            "negatively_rated_messages": negatively_rated_messages or "",
            "current_conversation_sentiment": current_conversation_sentiment or "",
            "conversation_sentiment_history": conversation_sentiment_history or "",
            "what_feels_real": what_feels_real or "",
            "user_preferences": user_preferences or "",
            "user_address_preferences": user_address_preferences or "",
            "system_time": system_time,
            "learn_information_prompt_str": learn_information_prompt_str,
        }

        populated_template = prompt.invoke(prompt_vars)

        return populated_template
