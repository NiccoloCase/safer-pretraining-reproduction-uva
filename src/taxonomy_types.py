from typing import TypedDict, Dict

class BinaryTaxonomy(TypedDict):
    H: bool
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