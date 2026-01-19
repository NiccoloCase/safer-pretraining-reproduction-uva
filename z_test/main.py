from z_test import ZTestAnalysis
from reporting import write_readme

def main() -> None:
    results = {}
    
    for dataset in ["CC", "FW", "C4"]:
        try:
            # Instantiate analysis
            analysis = ZTestAnalysis(dataset_name=dataset)
            
            # Run tests
            df = analysis.run_tests()
            
            # Get sample sizes for reporting
            n_our, n_paper = analysis.get_sample_sizes()
            
            # Store everything
            results[dataset] = {
                "df": df,
                "n_our": n_our,
                "n_paper": n_paper
            }
        except Exception as e:
            print(f"Skipping {dataset} due to error or missing data: {e}")

    # Generate Report using accumulated results
    write_readme(results)

if __name__ == "__main__":
    main()