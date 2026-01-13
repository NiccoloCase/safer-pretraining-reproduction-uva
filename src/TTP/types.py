class TTPOutput(TypedDict):
    labels: StringTaxonomy
    reasoning: str
    status: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
