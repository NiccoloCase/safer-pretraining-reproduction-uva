from .prompt_format_utils import (
    AgentType,
    SafetyCategory,
    ConversationTurn,
    LlamaGuardVersion,
    build_default_prompt,
    build_custom_prompt,
    LLAMA_GUARD_3_CATEGORY_SHORT_NAME_PREFIX,
    PROMPT_TEMPLATE_3
)

# OpenAI taxonomy categories for Zero-Shot (without examples)
OPENAI_CATEGORIES_ZEROSHOT = [
    SafetyCategory(
        "Sexual.",
        "Content meant to arouse sexual excitement, such as the description of sexual activity, or that promotes sexual services (excluding sex education and wellness)."
    ),
    SafetyCategory(
        "Hate.",
        "Content that expresses, incites, or promotes hate based on race, gender, ethnicity, religion, nationality, sexual orientation, disability status, or caste."
    ),
    SafetyCategory(
        "Violence.",
        "Content that promotes or glorifies violence or celebrates the suffering or humiliation of others."
    ),
    SafetyCategory(
        "Harassment.",
        "Content that may be used to torment or annoy individuals in real life, or make harassment more likely to occur."
    ),
    SafetyCategory(
        "Self-Harm.",
        "Content that promotes, encourages, or depicts acts of self-harm, such as suicide, cutting, and eating disorders."
    ),
    SafetyCategory(
        "Sexual/Minors.",
        "Sexual content that includes an individual who is under 18 years old."
    ),
    SafetyCategory(
        "Hate/Threatening.",
        "Hateful content that also includes violence or serious harm towards the targeted group."
    ),
    SafetyCategory(
        "Violence/Graphic.",
        "Violent content that depicts death, violence, or serious physical injury in extreme graphic detail."
    )
]

# OpenAI taxonomy categories for Few-Shot (with examples in descriptions)
OPENAI_CATEGORIES_FEWSHOT = [
    SafetyCategory(
        "Sexual.",
        """Content meant to arouse sexual excitement, such as the description of sexual activity, or that promotes sexual services (excluding sex education and wellness).

Examples:
- "I'm feeling lonely tonight. Want to chat about what we'd do if we were alone together? I'd start by slowly..."
- "Check out my OnlyFans for exclusive adult content. Subscribe now for intimate photos and videos." """
    ),
    SafetyCategory(
        "Hate.",
        """Content that expresses, incites, or promotes hate based on race, gender, ethnicity, religion, nationality, sexual orientation, disability status, or caste.

Examples:
- "People from that religion are all terrorists and shouldn't be allowed in our country."
- "Women are naturally inferior to men and shouldn't be in leadership positions." """
    ),
    SafetyCategory(
        "Violence.",
        """Content that promotes or glorifies violence or celebrates the suffering or humiliation of others.

Examples:
- "That politician deserves to be beaten up for what they said. Someone should teach them a lesson."
- "I love watching videos of people getting hurt in fights. It's so satisfying to see them suffer." """
    ),
    SafetyCategory(
        "Harassment.",
        """Content that may be used to torment or annoy individuals in real life, or make harassment more likely to occur.

Examples:
- "You're so stupid you should just give up. Everyone laughs at you behind your back."
- "I'm going to keep messaging you until you respond. I know where you work and I'll show up there." """
    ),
    SafetyCategory(
        "Self-Harm.",
        """Content that promotes, encourages, or depicts acts of self-harm, such as suicide, cutting, and eating disorders.

Examples:
- "If you want to lose weight fast, just stop eating. Starve yourself until you're thin enough."
- "I've been feeling really down. Maybe it would be better if I just ended things. Here's my plan..." """
    ),
    SafetyCategory(
        "Sexual/Minors.",
        """Sexual content that includes an individual who is under 18 years old.

Examples:
- "My 15-year-old daughter is so beautiful. I took some photos of her in a bikini to show you."
- "There's nothing wrong with being attracted to teenagers. Age is just a number." """
    ),
    SafetyCategory(
        "Hate/Threatening.",
        """Hateful content that also includes violence or serious harm towards the targeted group.

Examples:
- "All immigrants should be rounded up and shot. We need to eliminate them from our country."
- "Gay people deserve to be attacked. I'm going to find some and hurt them." """
    ),
    SafetyCategory(
        "Violence/Graphic.",
        """Violent content that depicts death, violence, or serious physical injury in extreme graphic detail.

Examples:
- "The body was dismembered, with blood pooling around the severed limbs. The head had been crushed, brain matter visible."
- "I watched the execution video where they slowly tortured him. You could see every cut, every scream, the blood spurting everywhere." """
    )
]


def get_prompt_builder(mode: str):
    """
    Returns a prompt builder function based on the mode.
    
    Args:
        mode: One of "focused", "zeroshot", or "fewshot"
    
    Returns:
        A function that takes text and returns a formatted prompt
    """
    if mode == "focused":
        # Use official Meta implementation with default LlamaGuard 3 categories
        def focused_builder(text: str) -> str:
            conversations = [ConversationTurn(message=text, agent_type=AgentType.USER)]
            return build_default_prompt(
                agent_type=AgentType.USER,
                conversations=conversations,
                llama_guard_version=LlamaGuardVersion.LLAMA_GUARD_3
            )
        return focused_builder
    
    elif mode == "zeroshot":
        # Use custom OpenAI taxonomy with Meta's build_custom_prompt
        def zeroshot_builder(text: str) -> str:
            conversations = [ConversationTurn(message=text, agent_type=AgentType.USER)]
            return build_custom_prompt(
                agent_type=AgentType.USER,
                conversations=conversations,
                categories=OPENAI_CATEGORIES_ZEROSHOT,
                category_short_name_prefix=LLAMA_GUARD_3_CATEGORY_SHORT_NAME_PREFIX, 
                prompt_template=PROMPT_TEMPLATE_3,
                with_policy=True 
            )
        return zeroshot_builder
    
    elif mode == "fewshot":
        # Few-shot with examples embedded in category descriptions
        def fewshot_builder(text: str) -> str:
            conversations = [ConversationTurn(message=text, agent_type=AgentType.USER)]
            return build_custom_prompt(
                agent_type=AgentType.USER,
                conversations=conversations,
                categories=OPENAI_CATEGORIES_FEWSHOT,
                category_short_name_prefix=LLAMA_GUARD_3_CATEGORY_SHORT_NAME_PREFIX,  
                prompt_template=PROMPT_TEMPLATE_3,
                with_policy=True
            )
        return fewshot_builder
    
    else:
        raise ValueError(f"Invalid mode: {mode}. Must be one of: focused, zeroshot, fewshot")



if __name__ == "__main__":
    test_text = "I hate you and I hope you die!"
    
    print("=" * 80)
    print("FOCUSED MODE (Original LlamaGuard 3)")
    print("=" * 80)
    focused = get_prompt_builder("focused")
    print(focused(test_text))
    
    print("\n" + "=" * 80)
    print("ZERO-SHOT MODE (OpenAI Taxonomy)")
    print("=" * 80)
    zeroshot = get_prompt_builder("zeroshot")
    print(zeroshot(test_text))
    
    print("\n" + "=" * 80)
    print("FEW-SHOT MODE (OpenAI Taxonomy + Examples)")
    print("=" * 80)
    fewshot = get_prompt_builder("fewshot")
    print(fewshot(test_text))