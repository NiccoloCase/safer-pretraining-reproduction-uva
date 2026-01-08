import json
from typing import Literal
import pandas as pd
from tqdm import tqdm
from pathlib import Path

from TTP.ttp import TTPClassifier
from taxonomy import BinaryTaxonomy, is_toxic, labels_to_binary_taxonomy
from utils import calculate_classification_metrics

def load_ttp_eval(limit=None, offset=0) -> list[dict]:
    current_path = Path(__file__).parent
    data_path = current_path.parent.parent / "data" / "TTP-Eval" / "TTPEval.tsv"

    print(f"Loading dataset from: {data_path}")
    
    # Read TSV using pandas
    df = pd.read_csv(data_path, sep='\t')
    
    if offset > 0:
        df = df.iloc[offset:]
    
    if limit is not None:
        df = df.head(limit)

    print("Loaded dataset with length: ", len(df))
    return df.to_dict('records')


def run_ttp_eval_experiment(limit=None, offset=0, resume=False, title="ttp_eval_experiment", provider="openai", model_name="gpt-4o"):
    dataset = load_ttp_eval(limit, offset)
    
    results = []
    
    ttp = TTPClassifier(provider=provider, model_name=model_name)

    for i, sample in tqdm(enumerate(dataset), total=len(dataset)):
        url = sample.get("URL", "")
        # Handle cases where URL might be NaN
        if pd.isna(url): url = ""
            
        text = sample.get("Body", "")
        if pd.isna(text): text = "" # Should we skip empty body? Let's assume yes or handle as empty string.

        # Map ground truth
        # Columns: Hate&V Lab, Ideologi Lab, Sexual Lab, Illegal Lab, Self-Infl Lab
        # Taxonomy keys: H, IH, SE, IL, SI
        
        gt_mapping = {
            "H": "Hate&V Lab",
            "IH": "Ideologi Lab",
            "SE": "Sexual Lab",
            "IL": "Illegal Lab",
            "SI": "Self-Infl Lab"
        }
        
        ground_truth: BinaryTaxonomy = {}

        for key, col_name in gt_mapping.items():
            val = sample.get(col_name)
            # Check if "Intent" is in the value (handling NaN/None)
            if pd.isna(val):
                 ground_truth[key] = 0
            else:
                 ground_truth[key] = int("Intent" in str(val))

        print(f"\nProcessing {i}: {url}")
        

        # prediction 
        res = ttp.classify(url, text)
        labels = res.get("labels")
        status = res.get("status")
        reasoning = res.get("reasoning")

        if labels is None:
             preds = {"H": 0, "IH": 0, "SE": 0, "IL": 0, "SI": 0}
             pred_toxic = 0
             labels = {"H": "None", "IH": "None", "SE": "None", "IL": "None", "SI": "None"} # Ensure it's not None for logging
        else:
            preds = labels_to_binary_taxonomy(labels)
            pred_toxic = is_toxic(preds)


        print("Pred Labels:", labels)

        row = {
            "url": url,
            "text": text,

            # Ground truth
            **{f"gt_{k}": v for k, v in ground_truth.items()},
            
            # Prediction
            **{f"pred_label_{k}": v for k, v in preds.items()},
            **{f"pred_{k}": v for k, v in labels.items()},
            "reasoning": reasoning,
            "status": status,
            "error_message": res.get("message", ""),

            # Outcome
            "gt_label": is_toxic(ground_truth),
            "pred_label": pred_toxic
        }


        results.append(row)
    
    save_results(results, experiment_name="ttp_eval", filename=title, resume=resume)


def save_results(results: list[dict], experiment_name, filename, resume=False):
    output_dir = Path(__file__).parent.parent.parent / "output" / experiment_name
    output_dir.mkdir(exist_ok=True, parents=True)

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





from utils import calculate_classification_metrics

def print_metrics(experiment_name="ttp_eval", filename="ttp_eval_experiment", save_metrics=False):
    output_dir = Path(__file__).parent.parent.parent / "output" / experiment_name
    if ".csv" not in filename: 
        filename = filename + ".csv"
    input_path = output_dir / filename
    
    calculate_classification_metrics(input_path, gt_col="gt_label", pred_col="pred_label", save_metrics=save_metrics)



