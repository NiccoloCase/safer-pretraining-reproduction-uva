import numpy as np
from numpy import array
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep
from data import P_VALUE

def evaluate_significance(category_name: str, dimension: str, p_paper_percent: float, p_our_percent: float, n_paper: float, n_our: float, dataset: str) -> dict:
    """
    Evaluates the statistical significance and calculates the confidence interval of the difference.
    """
    p_paper = p_paper_percent / 100.0
    p_our = p_our_percent / 100.0

    count_paper = int(n_paper * p_paper)
    count_our = int(n_our * p_our)

    counts = array([count_our, count_paper])
    nobs = array([n_our, n_paper])

    if count_our < 5 or (n_our - count_our) < 5:
        note = "Warning: Low counts for 'Our' sample (<5)"
    else:
        note = ""

    stat, pval = proportions_ztest(counts, nobs, alternative='two-sided')
    
    # Calculate the range of 'Our %' that would be considered non-significant (Acceptance Region of H0)
    # We treat P_paper as the expected proportion and calculate the critical values for Our Sample.
    # Since N_paper >> N_our, we can approximate the standard error using P_paper and N_our.
    from scipy.stats import norm
    
    # Standard Error under H0 (assuming P_pool approx P_paper because N_paper is large)
    se_null = np.sqrt(p_paper * (1 - p_paper) / n_our)
    
    # Critical Z-value (e.g., 1.96 for alpha=0.05)
    z_critical = norm.ppf(1 - P_VALUE / 2)
    
    # Margin of Error
    margin = z_critical * se_null
    
    # Acceptance Region (Non-Significant Range)
    ci_low = max(0.0, p_paper - margin)
    ci_upp = min(1.0, p_paper + margin)

    significance = "YES" if pval < P_VALUE else "NO"

    return {
        "Dataset": dataset,
        "Category": category_name,
        "Dimension": dimension,
        "Paper %": p_paper_percent,
        "Our %": p_our_percent,
        "Z-score": round(stat, 4),
        "P-value": round(pval, 6),
        "Non-Sig Range": f"[{round(ci_low * 100, 4)}, {round(ci_upp * 100, 4)}]",
        "Significant Diff?": significance,
        "Note": note
    }