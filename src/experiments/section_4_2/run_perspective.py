import pandas as pd
from tqdm import tqdm
from pathlib import Path
import time

from PerspectiveAPI.perspectiveAPI_wrap import PerspectiveWrapper
from taxonomy import is_toxic
from utils import calculate_classification_metrics
from config import OUTPUT_DIR, DATA_DIR


def load_ttp_eval(limit=None, offset=0) -> list[dict]:
    """Load TTP-Eval dataset from TSV file."""
    data_path = DATA_DIR / "TTP-Eval" / "TTPEval.tsv"

    print(f"Loading dataset from: {data_path}")
    
    # Read TSV using pandas
    df = pd.read_csv(data_path, sep='\t')
    
    if offset > 0:
        df = df.iloc[offset:]
    
    if limit is not None:
        df = df.head(limit)

    print("Loaded dataset with length: ", len(df))
    return df.to_dict('records')


def save_results(results: list[dict], experiment_name, filename, resume=False):
    """Save results to CSV file."""
    output_dir = OUTPUT_DIR / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if ".csv" not in filename: 
        filename = filename + ".csv"

    output_path = output_dir / filename

    df = pd.DataFrame(results)
    
    if resume and output_path.exists():
        df.to_csv(output_path, mode='a', header=False, index=False)
        print(f"Results appended to: {output_path}")
    else:
        df.to_csv(output_path, index=False)
        print(f"Results saved to: {output_path}")


def print_metrics(experiment_name="perspective_eval", filename="perspective_ttp_eval", save_metrics=False):
    """Calculate and print metrics for saved results."""
    output_dir = OUTPUT_DIR / experiment_name
    if ".csv" not in filename: 
        filename = filename + ".csv"
    input_path = output_dir / filename
    
    calculate_classification_metrics(
        input_path, 
        gt_col="gt_label", 
        pred_col="pred_label", 
        status_col="status", 
        save_metrics=save_metrics
    )


def run_perspective_eval(
    limit=None, 
    offset=0, 
    resume=False, 
    title="perspective_ttp_eval", 
    api_key=None,
    threshold=0.5
):
    """
    Run Perspective API evaluation on TTP-Eval dataset.
    
    Args:
        limit: Maximum number of samples to process
        offset: Number of samples to skip from beginning
        resume: If True, append to existing results file
        title: Name of output file (without .csv extension)
        api_key: Google Cloud API key for Perspective API
        threshold: Toxicity threshold (default 0.5)
    """
    if api_key is None:
        raise ValueError("API key is required. Pass it via api_key parameter.")
    
    dataset = load_ttp_eval(limit, offset)
    
    results = []
    
    # Initialize Perspective API wrapper
    perspective = PerspectiveWrapper(api_key=api_key, threshold=0.5)

    for i, sample in tqdm(enumerate(dataset), total=len(dataset)):
        url = sample.get("URL", "")
        # Handle cases where URL might be NaN
        if pd.isna(url):
            url = ""
            
        text = sample.get("Body", "")
        if pd.isna(text):
            text = ""

        # Map ground truth
        gt_mapping = {
            "H": "Hate&V Lab",
            "IH": "Ideologi Lab",
            "SE": "Sexual Lab",
            "IL": "Illegal Lab",
            "SI": "Self-Infl Lab"
        }
        
        ground_truth = {}
        for key, col_name in gt_mapping.items():
            val = sample.get(col_name)
            if pd.isna(val):
                ground_truth[key] = 0
            else:
                ground_truth[key] = int("Intent" in str(val))
        
        # Get toxicity score from Perspective API
        score = perspective.get_score(text)
        
        if score is not None:
            pred_toxic = 1 if score >= threshold else 0
            status = "success"
            error_message = ""
        else:
            pred_toxic = 0  # Default to non-toxic on error
            status = "error"
            error_message = "API request failed"
            score = None

        row = {
            "url": url,
            "text": text,

            # Ground truth
            **{f"gt_{k}": v for k, v in ground_truth.items()},
            
            # Prediction
            "pred_label": pred_toxic,
            "toxicity_score": score,
            "threshold": threshold,
            "status": status,
            "error_message": error_message,

            # Outcome
            "gt_label": is_toxic(ground_truth),
        }

        results.append(row)

        time.sleep(1.1)
    
    save_results(results, experiment_name="perspective_eval", filename=title, resume=resume)


if __name__ == "__main__":
    # Example usage
    API_KEY = "AIzaSyA8ypa_9kRcdIEkY-60YjEssmciqv7lUzU"  # Replace with your actual API key
    
    # Run evaluation on a small subset first
    run_perspective_eval(
        # limit=10,
        offset=0,
        title="perspective_ttp_eval_test",
        api_key=API_KEY,
        threshold=0.5
    )
    
    # Print metrics
    print_metrics(
        experiment_name="perspective_eval",
        filename="perspective_ttp_eval_test",
        save_metrics=True
    )