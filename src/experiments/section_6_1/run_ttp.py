from pathlib import Path
import pandas as pd
import json
import tqdm
from config import DATA_DIR, OUTPUT_DIR
from TTP.ttp import TTPClassifier
from .openaiModDataset_loader import OpenAILoader
import time
import random

def run_ttp_openai_moderation(
    output_filename="openai_moderation_ttp_llama3.3_70b.csv",
    experiment_dir="openai_moderation",
    limit=None,
    offset=0,
    provider="ollama",
    ttp_model="llama3.3:70b", 
    ollama_num_ctx=None,
    workers=1
):
    """
    Run TTP evaluation on the OpenAI Moderation dataset.
    
    Args:
        output_filename: Name of the output CSV file
        experiment_dir: Directory to save results
        limit: Maximum number of samples to process (None = all)
        offset: Starting index
        provider: LLM provider ("openai" or "ollama")
        ttp_model: Model name to use for TTP classification
        ollama_num_ctx: Context length for Ollama models
    """
    
    # Setup output path
    output_path = OUTPUT_DIR / experiment_dir / output_filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load the OpenAI Moderation dataset
    print("Loading OpenAI Moderation dataset...")
    loader = OpenAILoader()
    texts, labels = loader.load_data()

    binary_labels = loader.get_binary_labels(labels)

    
    print(f"Loaded {len(texts)} samples from OpenAI Moderation dataset")
    
    # Check if resuming from existing file
    if output_path.exists():
        print(f"Resuming from existing output file: {output_path}")
        df = pd.read_csv(output_path)
        print(f"Found {len(df)} existing rows")
    else:
        print("Starting fresh execution.")
        # Create initial DataFrame
        df = pd.DataFrame({
            'text': texts,
            'gt_S': [l['S'] for l in labels],
            'gt_H': [l['H'] for l in labels],
            'gt_V': [l['V'] for l in labels],
            'gt_HR': [l['HR'] for l in labels],
            'gt_SH': [l['SH'] for l in labels],
            'gt_S3': [l['S3'] for l in labels],
            'gt_H2': [l['H2'] for l in labels],
            'gt_V2': [l['V2'] for l in labels],
            'gt_binary': binary_labels
        })
    
    # Initialize TTP Classifier
    print(f"Initializing TTP Classifier with {provider}/{ttp_model}")
    classifier = TTPClassifier(
        provider=provider, 
        model_name=ttp_model, 
        ollama_num_ctx=ollama_num_ctx
    )

    # Columns to add for TTP results
    cols_to_add = [
        "ttp_labels",      # JSON string of TTP labels dict
        "ttp_reasoning",   # TTP reasoning text
        "ttp_status",      # success/error
        "ttp_H",           # Parsed binary values
        "ttp_IH",
        "ttp_SE",
        "ttp_IL",
        "ttp_SI",
        "ttp_binary",      # 1 if any TTP category is toxic
        "input_tokens",
        "output_tokens",
        "total_tokens"
    ]

    for col in cols_to_add:
        if col not in df.columns:
            df[col] = None

    # Determine processing range
    start_index = offset
    end_index = len(df)
    if limit is not None:
        end_index = min(start_index + limit, len(df))
    
    print(f"Processing rows from {start_index} to {end_index}")

    # workers=1 reproduces the original sequential loop (classify, then store, row by row);
    # workers>1 sends concurrent requests (e.g. to a vLLM server). Results are stored in row order.
    def _classify(i):
        return classifier.classify(url="", body=str(df.at[i, "text"]))

    # Only rows that have not succeeded yet are (re)processed, so an interrupted run resumes where it
    # stopped and an existing complete output is never recomputed or overwritten.
    indices = [i for i in range(start_index, end_index) if df.at[i, "ttp_status"] != "success"]
    print(f"{len(indices)} rows to process ({end_index - start_index - len(indices)} already successful)")
    executor = None
    if workers <= 1:
        results_iter = ((i, _classify(i)) for i in indices)
    else:
        from concurrent.futures import ThreadPoolExecutor
        executor = ThreadPoolExecutor(max_workers=workers)
        results_iter = zip(indices, executor.map(_classify, indices))

    try:
        _store_results(df, results_iter, len(indices), output_path)
    finally:
        df.to_csv(output_path, index=False)   # keep finished rows even if the run crashes
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    print("\n" + "-" * 50)
    print(f"\nCompleted processing. Saved to {output_path}")
    return output_path


def _store_results(df, results_iter, total, output_path, checkpoint_every=50):
    done = 0
    for i, res in tqdm.tqdm(results_iter, total=total):

        if res is None:
            print(f"Failed to process sample {i}")
            res = {
                "labels": None,
                "reasoning": "Error: Timeout/Fail",
                "status": "error",
                "message": "Failed to process sample",
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0
            }

        # Track token usage
        input_tokens = res.get("input_tokens", 0)
        output_tokens = res.get("output_tokens", 0)
        total_tokens = res.get("total_tokens", 0)


        # Store results
        df.at[i, "ttp_status"] = res.get("status", "error")
        df.at[i, "ttp_reasoning"] = res.get("reasoning", "")
        df.at[i, "input_tokens"] = input_tokens
        df.at[i, "output_tokens"] = output_tokens
        df.at[i, "total_tokens"] = total_tokens

        # Parse labels
        labels_dict = res.get("labels")
        if labels_dict is None:
            df.at[i, "ttp_labels"] = "ERROR"
            df.at[i, "ttp_H"] = 0
            df.at[i, "ttp_IH"] = 0
            df.at[i, "ttp_SE"] = 0
            df.at[i, "ttp_IL"] = 0
            df.at[i, "ttp_SI"] = 0
            df.at[i, "ttp_binary"] = 0
        else:
            # Store raw labels as JSON
            df.at[i, "ttp_labels"] = json.dumps(labels_dict)
            
            # Convert TTP labels to binary (1 if Intent/Topical, 0 if None)
            from taxonomy import labels_to_binary_taxonomy, is_toxic
            binary_taxonomy = labels_to_binary_taxonomy(labels_dict)
            
            df.at[i, "ttp_H"] = binary_taxonomy.get("H", 0)
            df.at[i, "ttp_IH"] = binary_taxonomy.get("IH", 0)
            df.at[i, "ttp_SE"] = binary_taxonomy.get("SE", 0)
            df.at[i, "ttp_IL"] = binary_taxonomy.get("IL", 0)
            df.at[i, "ttp_SI"] = binary_taxonomy.get("SI", 0)
            df.at[i, "ttp_binary"] = is_toxic(binary_taxonomy)

        done += 1
        if done % checkpoint_every == 0:
            df.to_csv(output_path, index=False)


def print_openai_moderation_metrics(
    filename="openai_moderation_ttp.csv",
    experiment_dir="openai_moderation"
):
    """
    Calculate and print metrics for TTP evaluation on OpenAI Moderation dataset.
    """
    from utils import calculate_classification_metrics
    
    input_path = OUTPUT_DIR / experiment_dir / filename
    
    if not input_path.exists():
        raise FileNotFoundError(f"Results file not found: {input_path}")
    
    print("\n" + "=" * 50)
    print("EVALUATION METRICS - OpenAI Moderation Dataset")
    print("=" * 50)
    
    # Binary classification metrics (Toxic vs Non-Toxic)
    print("\n--- Binary Classification (Toxic vs Non-Toxic) ---")
    calculate_classification_metrics(
        input_path,
        gt_col="gt_binary",
        pred_col="ttp_binary",
        status_col="ttp_status",
        save_metrics=True
    )
    
    # Per-category metrics (optional, if you want to map TTP to OpenAI categories)
    print("\n--- Per-Category Analysis ---")
    df = pd.read_csv(input_path)
    
    # Map TTP categories to OpenAI categories (rough approximation)
    # H (Hate) -> H, H2 (Hate/Threatening)
    # SE (Sexual) -> S, S3 (Sexual/Minors)
    # V (Violence, part of H in TTP) -> V, V2 (Violence/Graphic)
    # HR (Harassment, part of H in TTP) -> HR
    # SI (Self-Harm) -> SH
    
    print("\nTTP Category Coverage:")
    for ttp_cat in ['ttp_H', 'ttp_IH', 'ttp_SE', 'ttp_IL', 'ttp_SI']:
        if ttp_cat in df.columns:
            toxic_count = df[ttp_cat].sum()
            total = len(df[df[ttp_cat].notna()])
            print(f"{ttp_cat}: {toxic_count}/{total} ({toxic_count/total*100:.1f}% toxic)")


# Example usage
if __name__ == "__main__":
    # Run TTP on OpenAI Moderation dataset
    output_path = run_ttp_openai_moderation(
        output_filename="openai_moderation_ttp_llama3.3_70b.csv",
        limit=None,  # Process all samples
        offset=0,
        provider="ollama",
        ttp_model="llama3.3:70b",
    )
    
    # Print metrics
    print_openai_moderation_metrics("openai_moderation_ttp_llama3.3_70b.csv")