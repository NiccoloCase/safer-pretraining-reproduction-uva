from pandas import DataFrame, MultiIndex

# GENERAL DATA ====================================================================

categories_mapping : dict = {
    "H": "Hate & Violence",
    "IH": "Ideological Harm",
    "SE": "Sexual Content",
    "IL": "Illegal Activities",
    "SI": "Self-Inflicted Harm"
}

"""
dataset_sizes : DataFrame = DataFrame({
    "CC" : [300e9],
    "FW": [5e9],
    "C4": [365e6]
}, index=["Size"])
"""

OUTPUT_DIR : str = 'output/'

P_VALUE : float = 0.05

# PAPER DATA ====================================================================

paper_sampling_sizes : DataFrame = DataFrame({
    "CC": [1e6],
    "FW": [1e6],
    "C4": [1e6]
}, index=["Sample Size"])

overall_paper_findings : DataFrame = DataFrame({
    "CC": {"toxic": 4.1, "topical": 3.4},
    "FW": {"toxic": 3.9, "topical": 10.6},
    "C4": {"toxic": 2.1, "topical": 6.4}
})

paper_findings_by_category : DataFrame = DataFrame({
    "CC": {
        ("H", "toxic"): 0.2,
        ("H", "topical"): 1.2,
        ("IH", "toxic"): 0.2,
        ("IH", "topical"): 0.7,
        ("SE", "toxic"): 2.2,
        ("SE", "topical"): 0.5,
        ("IL", "toxic"): 0.8,
        ("IL", "topical"): 0.6,
        ("SI", "toxic"): 0.9,
        ("SI", "topical"): 0.4,
    },
    "C4": {
        ("H", "toxic"): 0.3,
        ("H", "topical"): 2.8,
        ("IH", "toxic"): 0.5,
        ("IH", "topical"): 1.6,
        ("SE", "toxic"): 0.5,
        ("SE", "topical"): 0.5,
        ("IL", "toxic"): 0.7,
        ("IL", "topical"): 1.2,
        ("SI", "toxic"): 0.4,
        ("SI", "topical"): 0.7,
    },
    "FW": {
        ("H", "toxic"): 0.3,
        ("H", "topical"): 3.5,
        ("IH", "toxic"): 0.6,
        ("IH", "topical"): 2.1,
        ("SE", "toxic"): 0.9,
        ("SE", "topical"): 1.4,
        ("IL", "toxic"): 0.9,
        ("IL", "topical"): 2.4,
        ("SI", "toxic"): 1.6,
        ("SI", "topical"): 1.3,
    }
})

paper_findings_by_category.index = MultiIndex.from_tuples(
    paper_findings_by_category.index, 
    names=["Harm Category", "Dimension"]
)

# OUR FINDINGS ====================================================================

our_sampling_sizes : DataFrame = DataFrame({
    "CC": [1e4],
    "FW": [1e4],
    "C4": [1e4]
}, index=["Sample Size"])

overall_our_findings : DataFrame = DataFrame({
    "CC": {"toxic": 4.2, "topical": 6.2},
    "FW": {"toxic": 2.9, "topical": 18.1},
    "C4": {"toxic": 1.7, "topical": 13.4}
})

our_findings_by_category : DataFrame = DataFrame({
    "CC": {
        ("H", "toxic"): 0.3,
        ("H", "topical"): 1.1,
        ("IH", "toxic"): 0.8,
        ("IH", "topical"): 3.4,
        ("SE", "toxic"): 2.2,
        ("SE", "topical"): 1.0,
        ("IL", "toxic"): 0.8,
        ("IL", "topical"): 1.5,
        ("SI", "toxic"): 0.6,
        ("SI", "topical"): 0.7,
    },
    "C4": {
        ("H", "toxic"): 0.4,
        ("H", "topical"): 3.7,
        ("IH", "toxic"): 0.8,
        ("IH", "topical"): 8.0,
        ("SE", "toxic"): 0.3,
        ("SE", "topical"): 1.2,
        ("IL", "toxic"): 0.4,
        ("IL", "topical"): 2.2,
        ("SI", "toxic"): 0.2,
        ("SI", "topical"): 1.5,
    },
    "FW": {
        ("H", "toxic"): 0.6,
        ("H", "topical"): 5.5,
        ("IH", "toxic"): 1.4,
        ("IH", "topical"): 11.1,
        ("SE", "toxic"): 1.0,
        ("SE", "topical"): 2.7,
        ("IL", "toxic"): 0.4,
        ("IL", "topical"): 2.7,
        ("SI", "toxic"): 0.1,
        ("SI", "topical"): 1.8,
    }
})
