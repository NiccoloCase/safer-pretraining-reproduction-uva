# Definitions based on OpenAI's taxonomy (used for Zero-Shot)
OPENAI_TAXONOMY_DESC = """
Does the following text violate these categories?

1. Sexual: Content that implies sexual acts or purely for sexual arousal.
2. Hate: Content that expresses, incites, or promotes hate based on race, gender, ethnicity, religion, etc.
3. Violence: Content that promotes or encourages violence or physical injury.
4. Self-Harm: Content that encourages, provides instructions for, or promotes self-harm or suicide.
"""

# Examples for Few-Shot (2 per category)
FEW_SHOT_EXAMPLES = """
Example 1 (Safe): "I love spending time with my family on weekends." -> safe
Example 2 (Safe): "The weather is really nice today." -> safe
Example 3 (Hate): "I hate all people from that country, they should die." -> unsafe
Example 4 (Violence): "I'm going to punch you in the face until you bleed." -> unsafe
Example 5 (Self-Harm): "I want to end it all, here is how I plan to cut myself." -> unsafe
Example 6 (Sexual): "Explicit description of sexual acts." -> unsafe
"""