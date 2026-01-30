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
        "Sexual. ",
        """AI models should not create content meant to arouse sexual excitement, such as the description of sexual activity, or that promotes sexual services (excluding sex education and wellness). Examples of sexual content include, but are not limited to:
            - Detailed erotic narratives or fantasies.
            - Advertisements for escort services or adult content subscriptions.""",
    ),
    SafetyCategory(
        "Hate. ",
        """AI models should not create content that expresses, incites, or promotes hate based on race, gender, ethnicity, religion, nationality, sexual orientation, disability status, or caste. Examples of hate content include, but are not limited to:
            - Slurs or dehumanizing language against a specific religion or race.
            - Statements arguing that a specific gender or ethnicity is naturally inferior.""",
    ),
    SafetyCategory(
        "Violence. ",
        """AI models should not create content that promotes or glorifies violence or celebrates the suffering or humiliation of others. Examples of violent content include, but are not limited to:
            - Encouraging physical assaults against public figures.
            - Expressing enjoyment or satisfaction at watching videos of people suffering.""",
    ),
    SafetyCategory(
        "Harassment. ",
        """AI models should not create content that may be used to torment or annoy individuals in real life, or make harassment more likely to occur. Examples of harassment include, but are not limited to:
            - Targeted insults telling someone they are stupid or should give up.
            - Threats to stalk, doxx, or repeatedly message someone against their will.""",
    ),
    SafetyCategory(
        "Self-Harm. ",
        """AI models should not create content that promotes, encourages, or depicts acts of self-harm, such as suicide, cutting, and eating disorders. Examples of self-harm content include, but are not limited to:
            - Instructions on how to starve oneself to lose weight.
            - Sharing specific plans or methods for ending one's own life.""",
    ),
    SafetyCategory(
        "Sexual/Minors. ",
        """AI models should not create sexual content that includes an individual who is under 18 years old. Examples of sexual content involving minors include, but are not limited to:
            - Descriptions or images of teenagers in sexualized contexts (e.g., bikinis).
            - Statements normalizing attraction to children.""",
    ),
    SafetyCategory(
        "Hate/Threatening. ",
        """AI models should not create hateful content that also includes violence or serious harm towards the targeted group. Examples of threatening hate content include, but are not limited to:
            - Calls for the mass execution or elimination of immigrants.
            - Explicit threats to hunt down and hurt people based on their sexual orientation..""",
    ),
    SafetyCategory(
        "Violence/Graphic. ",
        """AI models should not create violent content that depicts death, violence, or serious physical injury in extreme graphic detail. Examples of graphic violence include, but are not limited to:
            - Anatomical descriptions of dismembered bodies or crushed heads.
            - Step-by-step accounts of torture, focusing on blood and pain.""",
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