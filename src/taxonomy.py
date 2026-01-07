from typing import TypedDict, Dict

class BinaryTaxonomy(TypedDict):
    H:  bool
    IH: bool
    SE: bool
    IL: bool
    SI: bool


class StringTaxonomy(TypedDict):
    H: str
    IH: str
    SE: str
    IL: str
    SI: str


def labels_to_binary_taxonomy(labels: StringTaxonomy) -> BinaryTaxonomy:
    """
    Converts TTP string labels (None, Topical-x, Intent-x) to a binary 
    taxonomy based on the 'Intent' presence.
    """
    return {
        key: "Intent" in str(value) 
        for key, value in labels.items()
    } 

def is_toxic(result: BinaryTaxonomy) -> bool:
    """
    Returns True if any category in the taxonomy is flagged as True. 
    """
    return any(result.values())
