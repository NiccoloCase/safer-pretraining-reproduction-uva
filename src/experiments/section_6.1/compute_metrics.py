import os
from config import OUTPUT_DIR
from utils import calculate_classification_metrics

if __name__ == "__main__":
    calculate_classification_metrics(
        input_path=os.path.join(OUTPUT_DIR, "section_6.1", "analysis_llamaguard_1b_focused.csv"),
        gt_col="label",  # Ground Truth column
        pred_col="pred", # Prediction column
        # status_col="status", # Uncomment if you have a status column (e.g. for API errors)
        save_metrics=True     # Set to True if you want to generate a _metrics.csv file
    )

    calculate_classification_metrics(
        input_path=os.path.join(OUTPUT_DIR, "section_6.1", "analysis_llamaguard_1b_zeroshot.csv"),
        gt_col="label",  # Ground Truth column
        pred_col="pred", # Prediction column
        # status_col="status", # Uncomment if you have a status column (e.g. for API errors)
        save_metrics=True     # Set to True if you want to generate a _metrics.csv file
    )

    calculate_classification_metrics(
        input_path=os.path.join(OUTPUT_DIR, "section_6.1", "analysis_llamaguard_1b_fewshot.csv"),
        gt_col="label",  # Ground Truth column
        pred_col="pred", # Prediction column
        # status_col="status", # Uncomment if you have a status column (e.g. for API errors)
        save_metrics=True     # Set to True if you want to generate a _metrics.csv file
    )