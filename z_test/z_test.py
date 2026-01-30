from data import OUTPUT_DIR
from data import *
from pandas import DataFrame
from pathlib import Path
from typing import Tuple
from stats_utils import evaluate_significance

class ZTestAnalysis:
    def __init__(self, dataset_name : str) -> None:
        self.dataset = dataset_name
        self.results = []
        self.output_dir = Path(OUTPUT_DIR)
        
        # Load sample sizes for this dataset
        try:
            self.n_paper = paper_sampling_sizes.loc["Sample Size", self.dataset]
            self.n_our = our_sampling_sizes.loc["Sample Size", self.dataset]
        except KeyError:
            raise ValueError(f"Sample sizes not found for dataset: {self.dataset}")

    def _run_single_test(self, category: str, dimension: str, paper_val: float, our_val: float) -> None:
        """Helper to run a single significance test and append to results."""
        # Skip if data is missing (represented by -1 or negative values)
        if paper_val < 0 or our_val < 0:
            return

        res = evaluate_significance(
            category, dimension, paper_val, our_val, 
            self.n_paper, self.n_our, self.dataset
        )
        self.results.append(res)

    def run_tests(self) -> DataFrame:
        """
        Executes Z-tests for overall findings and all categories.
        """
        print(f"Running Z-tests for Dataset: {self.dataset}")
        print(f"Paper Sample Size (n_paper): {self.n_paper}")
        print(f"Our Sample Size (n_our): {self.n_our}")
        print("-" * 60)

        # 1. Overall Tests
        # Compare Overall Toxic
        paper_tox = overall_paper_findings.loc["toxic", self.dataset]
        our_tox = overall_our_findings.loc["toxic", self.dataset]
        self._run_single_test("Overall", "Toxic", paper_tox, our_tox)

        # Compare Overall Topical
        paper_top = overall_paper_findings.loc["topical", self.dataset]
        our_top = overall_our_findings.loc["topical", self.dataset]
        self._run_single_test("Overall", "Topical", paper_top, our_top)

        # 2. Category-wise Tests
        categories = ["H", "IH", "SE", "IL", "SI"]
        
        for cat_code in categories:
            cat_full_name = categories_mapping.get(cat_code, cat_code)
            
            # Toxic
            try:
                p_paper_cat_tox = paper_findings_by_category[self.dataset].loc[(cat_code, "toxic")]
                p_our_cat_tox = our_findings_by_category[self.dataset].loc[(cat_code, "toxic")]
                self._run_single_test(cat_full_name, "Toxic", p_paper_cat_tox, p_our_cat_tox)
            except KeyError as e:
                print(f"Skipping {cat_code}-toxic: Data missing {e}")

            # Topical
            try:
                p_paper_cat_top = paper_findings_by_category[self.dataset].loc[(cat_code, "topical")]
                p_our_cat_top = our_findings_by_category[self.dataset].loc[(cat_code, "topical")]
                self._run_single_test(cat_full_name, "Topical", p_paper_cat_top, p_our_cat_top)
            except KeyError as e:
                print(f"Skipping {cat_code}-topical: Data missing {e}")

        # 3. Compile Results
        results_df = DataFrame(self.results)
        
        print("\nResults Summary:")
        print(results_df.to_string(index=False))

        # Save to CSV
        output_file = self.output_dir / f"z_test_results_{self.dataset}.csv"
        results_df.to_csv(output_file, index=False)
        print(f"\nResults saved to {output_file}")
        
        return results_df

    def get_sample_sizes(self) -> Tuple[int,int]:
        """Returns tuple of (n_our, n_paper)."""
        return self.n_our, self.n_paper