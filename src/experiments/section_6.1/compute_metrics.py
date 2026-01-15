import os
from config import OUTPUT_DIR
from utils import calculate_classification_metrics

files = [
    "analysis_llamaguard_1b_focused.csv",
    "analysis_llamaguard_1b_zeroshot.csv",
    "analysis_llamaguard_1b_fewshot.csv",

    "analysis_llamaguard_8b_focused.csv",
    "analysis_llamaguard_8b_zeroshot.csv",
    "analysis_llamaguard_8b_fewshot.csv"
]

if __name__ == "__main__":

    for file in files:
        file_path = os.path.join(OUTPUT_DIR, "section_6.1", file)
        if not os.path.exists(file_path):
            print(f"Error: Required file '{file}' not found in output directory.")
            print("Please run 'run_llama.py' experiments first to generate the necessary output files.")
            continue

        calculate_classification_metrics(
            input_path=file_path,
            gt_col="label",  # Ground Truth column
            pred_col="pred", # Prediction column
            # status_col="status", # Uncomment if you have a status column (e.g. for API errors)
            save_metrics=True     # Set to True if you want to generate a _metrics.csv file
        )
