import pandas as pd
from pathlib import Path

def calculate_classification_metrics(input_path: str | Path, gt_col: str, pred_col: str, save_metrics: bool = False):
    """
    Load a CSV/TSV file and calculate usage metrics (Accuracy, Precision, Recall, F1)
    based on ground truth and prediction columns.
    
    Args:
        input_path: Path to the CSV file.
        gt_col: Column name for ground truth (0/1 or similar).
        pred_col: Column name for predictions (0/1 or similar).
        save_metrics: If True, saves a CSV with the metrics in the same folder.
    """
    input_path = Path(input_path)
    if not input_path.exists():
        print(f"Error: File {input_path} does not exist.")
        return

    # Determine separator based on extension
    sep = '\t' if input_path.suffix == '.tsv' else ','
    
    try:
        df = pd.read_csv(input_path, sep=sep)
    except Exception as e:
        print(f"Error reading file {input_path}: {e}")
        return
    
    # Ensure columns exist
    if gt_col not in df.columns or pred_col not in df.columns:
        print(f"Error: Required columns '{gt_col}' and '{pred_col}' not found in {input_path}.")
        print(f"Available columns: {df.columns.tolist()}")
        return

    y_true = df[gt_col]
    y_pred = df[pred_col]

    # Calculate metrics manually
    tp = sum((y_true == 1) & (y_pred == 1))
    tn = sum((y_true == 0) & (y_pred == 0))
    fp = sum((y_true == 0) & (y_pred == 1))
    fn = sum((y_true == 1) & (y_pred == 0))
    
    total = tp + tn + fp + fn
    
    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"--- Metrics for {input_path.name} ---")
    print(f"Columns: GT='{gt_col}', Pred='{pred_col}'")
    print(f"Total samples: {total}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("--------------------------------")

    if save_metrics:
        metrics_data = {
            "model": [input_path.stem],
            "total_samples": [total],
            "accuracy": [accuracy],
            "precision": [precision],
            "recall": [recall],
            "f1_score": [f1]
        }
        output_filename = input_path.stem + "_metrics.csv"
        output_path = input_path.parent / output_filename
        pd.DataFrame(metrics_data).to_csv(output_path, index=False)
        print(f"Metrics saved to: {output_path}")
