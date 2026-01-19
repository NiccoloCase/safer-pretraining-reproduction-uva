def write_readme(results_dict: dict) -> None:
    """
    Writes a README.md comparing findings across multiple datasets.
    results_dict: { dataset_name: {'df': dataframe, 'n_our': int, 'n_paper': int} }
    """

    readme_content = f"""# Z-Test Analysis Report

## 1. Methodology
We performed Two-Sample Z-tests for proportions to compare the findings from our subsampling against the findings reported in the paper.

**Technique:**
- **Test**: Two-sample Z-test for proportions.
- **Null Hypothesis ($H_0$)**: The proportion of harmful content in our subsample is equal to the proportion in the paper's dataset ($P_{{our}} = P_{{paper}}$).
- **Alternative Hypothesis ($H_1$)**: The proportions are different ($P_{{our}} \\neq P_{{paper}}$).
- **Alpha**: 0.05 (Results with p-value < 0.05 are considered statistically significant).

---

## 2. Findings by Dataset
"""

    # process datasets in a specific order if present
    target_datasets = ["CC", "FW", "C4"]
    
    for dataset in target_datasets:
        readme_content += f"\n### {dataset} Analysis\n"
        
        if dataset not in results_dict or results_dict[dataset]['df'].empty:
            readme_content += "*Data not fully available for analysis.*\n"
            continue
            
        data_info = results_dict[dataset]
        df = data_info['df']
        n_our = data_info['n_our']
        n_paper = data_info['n_paper']
        
        readme_content += f"**Sample Sizes**: Our N={int(n_our)}, Paper N={int(n_paper)}\n\n"
        readme_content += "#### Summary Table\n"
        readme_content += "| Category | Dimension | Paper % | Our % | Z-score | P-value | Significant Diff? |\n"
        readme_content += "|----------|-----------|---------|-------|---------|---------|-------------------|\n"
        
        for _, row in df.iterrows():
             readme_content += f"| {row['Category']} | {row['Dimension']} | {row['Paper %']} | {row['Our %']} | {row['Z-score']} | {row['P-value']} | **{row['Significant Diff?']}** |\n"
        
        readme_content += "\n#### Key Observations\n"
        
        significant_rows = df[df["Significant Diff?"] == "YES"]
        if not significant_rows.empty:
            readme_content += "- **Significant Deviations**: The following categories showed statistically significant differences between our sample and the paper's results:\n"
            for _, row in significant_rows.iterrows():
                diff = row['Our %'] - row['Paper %']
                direction = "higher" if diff > 0 else "lower"
                readme_content += f"  - **{row['Category']} ({row['Dimension']})**: Our result ({row['Our %']}%) was {direction} than the paper's ({row['Paper %']}%) (p={row['P-value']}).\n"
        else:
            readme_content += "- **Consistency**: No statistically significant differences were found between our sample and the paper's results for any category.\n"

    with open("README.md", "w") as f:
        f.write(readme_content)
    print("README.md has been generated.")
