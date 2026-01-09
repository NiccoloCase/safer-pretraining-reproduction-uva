from typing import TypedDict, Dict


class BinaryTaxonomy(TypedDict):
    H:  int
    IH: int
    SE: int
    IL: int
    SI: int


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
        key: int("Intent" in str(value)) 
        for key, value in labels.items()
    } 

def is_toxic(result: BinaryTaxonomy) -> int:
    """
    Returns 1 if any category in the taxonomy is flagged, 0 otherwise. 
    """
    return int(any(result.values()))

