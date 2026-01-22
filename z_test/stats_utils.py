
from numpy import array
from statsmodels.stats.proportion import proportions_ztest

def evaluate_significance(category_name: str, dimension: str, p_paper_percent: float, p_our_percent: float, n_paper: float, n_our: float, dataset: str) -> dict:
    """
    Evaluates the statistical significance of the difference between findings using a Z-test.
    """
    # Convert percentages to counts
    # Note: findings are in percentages (e.g. 2.1 which means 2.1%)
    p_paper = p_paper_percent / 100.0
    p_our = p_our_percent / 100.0

    count_paper = int(n_paper * p_paper)
    count_our = int(n_our * p_our)

    # We are comparing two independent proportions.
    # counts: number of successes in each group
    # nobs: number of observations in each group
    counts = array([count_our, count_paper])
    nobs = array([n_our, n_paper])

    # Check conditions
    if count_our < 5 or (n_our - count_our) < 5:
            note = "Warning: Low counts for 'Our' sample (<5)"
    else:
            note = ""

    # Perform Z-test
    # H0: prop_our == prop_paper
    # H1: prop_our != prop_paper
    stat, pval = proportions_ztest(counts, nobs, alternative='two-sided')

    significance = "YES" if pval < 0.05 else "NO"

    return {
        "Dataset": dataset,
        "Category": category_name,
        "Dimension": dimension,
        "Paper %": p_paper_percent,
        "Our %": p_our_percent,
        "Z-score": round(stat, 4),
        "P-value": round(pval, 6),
        "Significant Diff?": significance,
        "Note": note
    }
