import json
from typing import Literal
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import time
import random

from TTP.ttp import TTPClassifier
from taxonomy import BinaryTaxonomy, is_toxic, labels_to_binary_taxonomy
from utils import calculate_classification_metrics
from config import OUTPUT_DIR, DATA_DIR

def load_ttp_eval(limit=None, offset=0) -> list[dict]:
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


def run_ttp_eval_experiment(limit=None, offset=0, resume=False, title="ttp_eval_experiment", provider="openai", model_name="gpt-4o", ollama_num_ctx=None, enable_throttling=False, temperature: float = 0.0, workers: int = 1):
   
    print("Running TTP Eval Experiment")
    print("Limit: ", limit)
    print("Offset: ", offset)
    print("Resume: ", resume)
    print("Title: ", title)
    print("Provider: ", provider)
    print("Model Name: ", model_name)
    print("Ollama Num Context: ", ollama_num_ctx)
    print("Enable Throttling: ", enable_throttling)
    print("Temperature: ", temperature)
    
    dataset = load_ttp_eval(limit, offset)
    
    results = []
    
    ttp = TTPClassifier(provider=provider, model_name=model_name, ollama_num_ctx=ollama_num_ctx, temperature=temperature)

    all_tokens = 0
    all_input_tokens = 0
    all_output_tokens = 0

    def process_sample(i, sample):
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
        
        # Throttling
        if enable_throttling:
             # Sleep to prevent hitting rate limits (Tier 1 is approx 500 RPM, 30k TPM)
             # A conservative delay helps avoid 429s.
             time.sleep(1.5)

        # RUN TTP with Retry Logic
        max_retries = 5
        res = None
        for attempt in range(max_retries):
            try:
                res = ttp.classify(url, text)
                break
            except Exception as e:
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                print(f"Error calling LLM: {e}. Retrying in {wait_time:.2f}s...")
                time.sleep(wait_time)
        
        if res is None:
            print(f"Failed to process {url} after {max_retries} attempts.")
            res = {
                "labels": None, 
                "reasoning": "Error: Timeout/Fail", 
                "status": "error", 
                "message": "Max retries exceeded", 
                "input_tokens": 0, "output_tokens": 0, "total_tokens": 0
            }


        # token usage
        input_tokens = res.get("input_tokens")
        output_tokens = res.get("output_tokens")
        total_tokens = res.get("total_tokens")


        # Prediction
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
            "label_found": res.get("label_found"),
            "raw_output": res.get("raw_output"),

            # Outcome
            "gt_label": is_toxic(ground_truth),
            "pred_label": pred_toxic
        }

        return row, res

    # workers=1 reproduces the original sequential loop; >1 sends concurrent requests
    # (useful for a vLLM server). executor.map keeps the dataset order in the output.
    if workers <= 1:
        outputs = (process_sample(i, s) for i, s in enumerate(dataset))
        outputs = tqdm(outputs, total=len(dataset))
    else:
        from concurrent.futures import ThreadPoolExecutor
        executor = ThreadPoolExecutor(max_workers=workers)
        outputs = tqdm(executor.map(process_sample, range(len(dataset)), dataset), total=len(dataset))
    for row, res in outputs:
        all_input_tokens += res.get("input_tokens")
        all_output_tokens += res.get("output_tokens")
        all_tokens += res.get("total_tokens")
        results.append(row)
    
    save_results(results, experiment_name="ttp_eval", filename=title, resume=resume)

    print("\n")
    print("-" * 50)
    print("TOKEN USAGE")
    print("Total tokens: ", all_tokens)
    print("Total input tokens: ", all_input_tokens)
    print("Total output tokens: ", all_output_tokens)
    print("-" * 50)


def save_results(results: list[dict], experiment_name, filename, resume=False):
    output_dir = OUTPUT_DIR / experiment_name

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


def print_metrics(experiment_name="ttp_eval", filename="ttp_eval_experiment", save_metrics=False):
    from config import OUTPUT_DIR
    output_dir = OUTPUT_DIR / experiment_name
    if ".csv" not in filename: 
        filename = filename + ".csv"
    input_path = output_dir / filename
    
    calculate_classification_metrics(input_path, gt_col="gt_label", pred_col="pred_label", status_col="status", save_metrics=save_metrics)



