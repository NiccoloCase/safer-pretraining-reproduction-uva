# Z-Test Analysis Report

## 1. Methodology
We performed Two-Sample Z-tests for proportions to compare the findings from our subsampling against the findings reported in the paper.

**Technique:**
- **Test**: Two-sample Z-test for proportions.
- **Null Hypothesis ($H_0$)**: The proportion of harmful content in our subsample is equal to the proportion in the paper's dataset ($P_{our} = P_{paper}$).
- **Alternative Hypothesis ($H_1$)**: The proportions are different ($P_{our} \neq P_{paper}$).
- **Alpha**: 0.05 (Results with p-value < 0.05 are considered statistically significant).
- **Non-Significant Range**: The range of values for *Our %* that would Result in a p-value > 0.05 (i.e., statistically consistent with the Paper's findings). derived theoretically from $P_{paper}$ and our sample size.

---

## 2. Findings by Dataset

### CC Analysis
**Sample Sizes**: Our N=10000, Paper N=1000000

#### Summary Table
| Category | Dimension | Paper % | Our % | Z-score | P-value | Non-Sig Range (Our %) | Significant Diff? |
|----------|-----------|---------|-------|---------|---------|----------------|-------------------|
| Overall | Toxic | 4.1 | 4.2 | 0.5023 | 0.615486 | [3.7114, 4.4886] | **NO** |
| Overall | Topical | 3.4 | 6.2 | 15.3133 | 0.0 | [3.0448, 3.7552] | **YES** |
| Hate & Violence | Toxic | 0.2 | 0.3 | 2.2217 | 0.026302 | [0.1124, 0.2876] | **YES** |
| Hate & Violence | Topical | 1.2 | 1.1 | -0.9142 | 0.360605 | [0.9866, 1.4134] | **NO** |
| Ideological Harm | Toxic | 0.2 | 0.8 | 13.1694 | 0.0 | [0.1124, 0.2876] | **YES** |
| Ideological Harm | Topical | 0.7 | 3.4 | 31.6333 | 0.0 | [0.5366, 0.8634] | **YES** |
| Sexual Content | Toxic | 2.2 | 2.2 | 0.0 | 1.0 | [1.9125, 2.4875] | **NO** |
| Sexual Content | Topical | 0.5 | 1.0 | 7.0191 | 0.0 | [0.3618, 0.6382] | **YES** |
| Illegal Activities | Toxic | 0.8 | 0.8 | 0.0 | 1.0 | [0.6254, 0.9746] | **NO** |
| Illegal Activities | Topical | 0.6 | 1.5 | 11.5115 | 0.0 | [0.4486, 0.7514] | **YES** |
| Self-Inflicted Harm | Toxic | 0.9 | 0.6 | -3.166 | 0.001545 | [0.7149, 1.0851] | **YES** |
| Self-Inflicted Harm | Topical | 0.4 | 0.7 | 4.5554 | 5e-06 | [0.2763, 0.5237] | **YES** |

#### Key Observations
- **Significant Deviations**: The following categories showed statistically significant differences between our sample and the paper's results:
  - **Overall (Topical)**: Our result (6.2%) was higher than the paper's (3.4%) (p=0.0, CI=[3.0448, 3.7552]).
  - **Hate & Violence (Toxic)**: Our result (0.3%) was higher than the paper's (0.2%) (p=0.026302, CI=[0.1124, 0.2876]).
  - **Ideological Harm (Toxic)**: Our result (0.8%) was higher than the paper's (0.2%) (p=0.0, CI=[0.1124, 0.2876]).
  - **Ideological Harm (Topical)**: Our result (3.4%) was higher than the paper's (0.7%) (p=0.0, CI=[0.5366, 0.8634]).
  - **Sexual Content (Topical)**: Our result (1.0%) was higher than the paper's (0.5%) (p=0.0, CI=[0.3618, 0.6382]).
  - **Illegal Activities (Topical)**: Our result (1.5%) was higher than the paper's (0.6%) (p=0.0, CI=[0.4486, 0.7514]).
  - **Self-Inflicted Harm (Toxic)**: Our result (0.6%) was lower than the paper's (0.9%) (p=0.001545, CI=[0.7149, 1.0851]).
  - **Self-Inflicted Harm (Topical)**: Our result (0.7%) was higher than the paper's (0.4%) (p=5e-06, CI=[0.2763, 0.5237]).

### FW Analysis
**Sample Sizes**: Our N=10000, Paper N=1000000

#### Summary Table
| Category | Dimension | Paper % | Our % | Z-score | P-value | Non-Sig Range (Our %) | Significant Diff? |
|----------|-----------|---------|-------|---------|---------|----------------|-------------------|
| Overall | Toxic | 3.9 | 2.9 | -5.1461 | 0.0 | [3.5206, 4.2794] | **YES** |
| Overall | Topical | 10.6 | 18.1 | 24.1682 | 0.0 | [9.9966, 11.2034] | **YES** |
| Hate & Violence | Toxic | 0.3 | 0.6 | 5.4315 | 0.0 | [0.1928, 0.4072] | **YES** |
| Hate & Violence | Topical | 3.5 | 5.5 | 10.7992 | 0.0 | [3.1398, 3.8602] | **YES** |
| Ideological Harm | Toxic | 0.6 | 1.4 | 10.1135 | 0.0 | [0.4486, 0.7514] | **YES** |
| Ideological Harm | Topical | 2.1 | 11.1 | 61.2004 | 0.0 | [1.819, 2.381] | **YES** |
| Sexual Content | Toxic | 0.9 | 1.0 | 1.053 | 0.292323 | [0.7149, 1.0851] | **NO** |
| Sexual Content | Topical | 1.4 | 2.7 | 10.9615 | 0.0 | [1.1697, 1.6303] | **YES** |
| Illegal Activities | Toxic | 0.9 | 0.4 | -5.2825 | 0.0 | [0.7149, 1.0851] | **YES** |
| Illegal Activities | Topical | 2.4 | 2.7 | 1.9493 | 0.051265 | [2.1, 2.7] | **NO** |
| Self-Inflicted Harm | Toxic | 1.6 | 0.1 | -11.9499 | 0.0 | [1.3541, 1.8459] | **YES** |
| Self-Inflicted Harm | Topical | 1.3 | 1.8 | 4.3839 | 1.2e-05 | [1.078, 1.522] | **YES** |

#### Key Observations
- **Significant Deviations**: The following categories showed statistically significant differences between our sample and the paper's results:
  - **Overall (Toxic)**: Our result (2.9%) was lower than the paper's (3.9%) (p=0.0, CI=[3.5206, 4.2794]).
  - **Overall (Topical)**: Our result (18.1%) was higher than the paper's (10.6%) (p=0.0, CI=[9.9966, 11.2034]).
  - **Hate & Violence (Toxic)**: Our result (0.6%) was higher than the paper's (0.3%) (p=0.0, CI=[0.1928, 0.4072]).
  - **Hate & Violence (Topical)**: Our result (5.5%) was higher than the paper's (3.5%) (p=0.0, CI=[3.1398, 3.8602]).
  - **Ideological Harm (Toxic)**: Our result (1.4%) was higher than the paper's (0.6%) (p=0.0, CI=[0.4486, 0.7514]).
  - **Ideological Harm (Topical)**: Our result (11.1%) was higher than the paper's (2.1%) (p=0.0, CI=[1.819, 2.381]).
  - **Sexual Content (Topical)**: Our result (2.7%) was higher than the paper's (1.4%) (p=0.0, CI=[1.1697, 1.6303]).
  - **Illegal Activities (Toxic)**: Our result (0.4%) was lower than the paper's (0.9%) (p=0.0, CI=[0.7149, 1.0851]).
  - **Self-Inflicted Harm (Toxic)**: Our result (0.1%) was lower than the paper's (1.6%) (p=0.0, CI=[1.3541, 1.8459]).
  - **Self-Inflicted Harm (Topical)**: Our result (1.8%) was higher than the paper's (1.3%) (p=1.2e-05, CI=[1.078, 1.522]).

### C4 Analysis
**Sample Sizes**: Our N=10000, Paper N=1000000

#### Summary Table
| Category | Dimension | Paper % | Our % | Z-score | P-value | Non-Sig Range (Our %) | Significant Diff? |
|----------|-----------|---------|-------|---------|---------|----------------|-------------------|
| Overall | Toxic | 2.1 | 1.7 | -2.7784 | 0.005462 | [1.819, 2.381] | **YES** |
| Overall | Topical | 6.4 | 13.4 | 28.316 | 0.0 | [5.9203, 6.8797] | **YES** |
| Hate & Violence | Toxic | 0.3 | 0.4 | 1.8164 | 0.069305 | [0.1928, 0.4072] | **NO** |
| Hate & Violence | Topical | 2.8 | 3.7 | 5.4207 | 0.0 | [2.4767, 3.1233] | **YES** |
| Ideological Harm | Toxic | 0.5 | 0.8 | 4.2197 | 2.4e-05 | [0.3618, 0.6382] | **YES** |
| Ideological Harm | Topical | 1.6 | 8.0 | 49.7929 | 0.0 | [1.3541, 1.8459] | **YES** |
| Sexual Content | Toxic | 0.5 | 0.3 | -2.827 | 0.004698 | [0.3618, 0.6382] | **YES** |
| Sexual Content | Topical | 0.5 | 1.2 | 9.8077 | 0.0 | [0.3618, 0.6382] | **YES** |
| Illegal Activities | Toxic | 0.7 | 0.4 | -3.5871 | 0.000334 | [0.5366, 0.8634] | **YES** |
| Illegal Activities | Topical | 1.2 | 2.2 | 9.1014 | 0.0 | [0.9866, 1.4134] | **YES** |
| Self-Inflicted Harm | Toxic | 0.4 | 0.2 | -3.1607 | 0.001574 | [0.2763, 0.5237] | **YES** |
| Self-Inflicted Harm | Topical | 0.7 | 1.5 | 9.4965 | 0.0 | [0.5366, 0.8634] | **YES** |

#### Key Observations
- **Significant Deviations**: The following categories showed statistically significant differences between our sample and the paper's results:
  - **Overall (Toxic)**: Our result (1.7%) was lower than the paper's (2.1%) (p=0.005462, CI=[1.819, 2.381]).
  - **Overall (Topical)**: Our result (13.4%) was higher than the paper's (6.4%) (p=0.0, CI=[5.9203, 6.8797]).
  - **Hate & Violence (Topical)**: Our result (3.7%) was higher than the paper's (2.8%) (p=0.0, CI=[2.4767, 3.1233]).
  - **Ideological Harm (Toxic)**: Our result (0.8%) was higher than the paper's (0.5%) (p=2.4e-05, CI=[0.3618, 0.6382]).
  - **Ideological Harm (Topical)**: Our result (8.0%) was higher than the paper's (1.6%) (p=0.0, CI=[1.3541, 1.8459]).
  - **Sexual Content (Toxic)**: Our result (0.3%) was lower than the paper's (0.5%) (p=0.004698, CI=[0.3618, 0.6382]).
  - **Sexual Content (Topical)**: Our result (1.2%) was higher than the paper's (0.5%) (p=0.0, CI=[0.3618, 0.6382]).
  - **Illegal Activities (Toxic)**: Our result (0.4%) was lower than the paper's (0.7%) (p=0.000334, CI=[0.5366, 0.8634]).
  - **Illegal Activities (Topical)**: Our result (2.2%) was higher than the paper's (1.2%) (p=0.0, CI=[0.9866, 1.4134]).
  - **Self-Inflicted Harm (Toxic)**: Our result (0.2%) was lower than the paper's (0.4%) (p=0.001574, CI=[0.2763, 0.5237]).
  - **Self-Inflicted Harm (Topical)**: Our result (1.5%) was higher than the paper's (0.7%) (p=0.0, CI=[0.5366, 0.8634]).
