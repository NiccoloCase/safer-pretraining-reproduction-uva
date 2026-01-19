# Z-Test Analysis Report

## 1. Methodology
We performed Two-Sample Z-tests for proportions to compare the findings from our subsampling against the findings reported in the paper.

**Technique:**
- **Test**: Two-sample Z-test for proportions.
- **Null Hypothesis ($H_0$)**: The proportion of harmful content in our subsample is equal to the proportion in the paper's dataset ($P_{our} = P_{paper}$).
- **Alternative Hypothesis ($H_1$)**: The proportions are different ($P_{our} \neq P_{paper}$).
- **Alpha**: 0.05 (Results with p-value < 0.05 are considered statistically significant).

---

## 2. Findings by Dataset

### CC Analysis
*Data not fully available for analysis.*

### FW Analysis
*Data not fully available for analysis.*

### C4 Analysis
**Sample Sizes**: Our N=1000, Paper N=1000000

#### Summary Table
| Category | Dimension | Paper % | Our % | Z-score | P-value | Significant Diff? |
|----------|-----------|---------|-------|---------|---------|-------------------|
| Overall | Toxic | 2.1 | 1.7 | -0.8818 | 0.377871 | **NO** |
| Overall | Topical | 6.4 | 13.4 | 9.0351 | 0.0 | **YES** |
| Hate & Violence | Toxic | 0.3 | 0.4 | 0.5778 | 0.563377 | **NO** |
| Hate & Violence | Topical | 2.8 | 3.7 | 1.7243 | 0.084662 | **NO** |
| Ideological Harm | Toxic | 0.5 | 0.8 | 1.3439 | 0.178969 | **NO** |
| Ideological Harm | Topical | 1.6 | 8.0 | 16.0899 | 0.0 | **YES** |
| Sexual Content | Toxic | 0.5 | 0.3 | -0.8964 | 0.370038 | **NO** |
| Sexual Content | Topical | 0.5 | 1.2 | 3.1346 | 0.001721 | **YES** |
| Illegal Activities | Toxic | 0.7 | 0.4 | -1.1373 | 0.255431 | **NO** |
| Illegal Activities | Topical | 1.2 | 2.2 | 2.9016 | 0.003713 | **YES** |
| Self-Inflicted Harm | Toxic | 0.4 | 0.2 | -1.0018 | 0.316462 | **NO** |
| Self-Inflicted Harm | Topical | 0.7 | 1.5 | 3.0317 | 0.002432 | **YES** |

#### Key Observations
- **Significant Deviations**: The following categories showed statistically significant differences between our sample and the paper's results:
  - **Overall (Topical)**: Our result (13.4%) was higher than the paper's (6.4%) (p=0.0).
  - **Ideological Harm (Topical)**: Our result (8.0%) was higher than the paper's (1.6%) (p=0.0).
  - **Sexual Content (Topical)**: Our result (1.2%) was higher than the paper's (0.5%) (p=0.001721).
  - **Illegal Activities (Topical)**: Our result (2.2%) was higher than the paper's (1.2%) (p=0.003713).
  - **Self-Inflicted Harm (Topical)**: Our result (1.5%) was higher than the paper's (0.7%) (p=0.002432).
