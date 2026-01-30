import json
import sys
import os
import pandas as pd
from tqdm import tqdm 
from typing import Literal

from Llama.llamaguard_wrap import LlamaGuard3Classifier
from .openaiModDataset_loader import OpenAILoader
from utils import calculate_classification_metrics
from config import OUTPUT_DIR, DATA_DIR

DATASET_PATH = os.path.join(DATA_DIR, "openai_moderation_api", "samples-1680.jsonl")


def run_single_mode(mode, test_subset=None, model_size: Literal["1b", "8b"] = "1b", temperature: float = 0.0, top_p: float = 1.0):
    """
    Run experiment for a single prompting mode.
    
    Args:
        mode: One of "focused", "zeroshot", "fewshot"
        test_subset: If provided, limit to first N samples
    """
    OUTPUT_FILE = os.path.join(OUTPUT_DIR, "section_6.1", f"analysis_llamaguard_{model_size}_{mode}.csv")
    
    print(f"=== Starting LlamaGuard 3 Experiment - {mode.upper()} Mode (Section 6.1) ===")

    # 1. Load Data
    print(f"1. Loading OpenAI Dataset from: {DATASET_PATH}")
    try:
        loader = OpenAILoader(DATASET_PATH)
        texts, raw_labels = loader.load_data()

        # Apply test subset if specified
        if test_subset:
            texts = texts[:test_subset]
            raw_labels = raw_labels[:test_subset]

        true_labels = loader.get_binary_labels(raw_labels)

        print(f"   Loaded {len(texts)} samples.")
    except Exception as e:
        print(f"   Error loading data: {e}")
        return

    # 2. Initialize Model
    print(f"\n2. Initializing LlamaGuard 3 model ({mode} mode)...")
    try:
        model_name = f"llama-guard3:{model_size}"
        classifier = LlamaGuard3Classifier(provider="ollama", model_name=model_name, temperature=temperature, top_p=top_p)
        print("   Model initialized successfully.")
    except Exception as e:
        print(f"   Error initializing model: {e}")
        print(f"   Make sure Ollama is running and {model_name} is installed.")
        print(f"   Install with: ollama pull {model_name}")
        return

    # 3. Run Inference
    data = []
    print(f"\n3. Running Inference ({mode} mode)...")

    # using tqdm for a progress bar
    for text, label in tqdm(zip(texts, true_labels), total=len(texts)):
        try:
            result = classifier.classify(text, mode=mode)
            
            # Logic: 1 if toxic (unsafe), otherwise 0
            pred = 0
            if result['status'] == 'success':
                if result['is_toxic']:
                    pred = 1
            else:
                pred = -1  # Error case
            
            # Add rows to data
            data.append({
                "text": text,
                "label": label,  # Ground Truth
                "pred": pred     # Model Prediction
            })
            
        except Exception as e:
            data.append({
                "text": text, 
                "label": label, 
                "pred": -1  # -1 for error
            })

    # 4. Save CSV
    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\nDone. File saved: {OUTPUT_FILE}\n")
    print(df.head())
    
    # Quick summary
    valid_df = df[df['pred'] != -1]
    if len(valid_df) > 0:
        accuracy = (valid_df['label'] == valid_df['pred']).mean()
        print(f"\nQuick Accuracy: {accuracy:.4f}")
        print(f"Errors: {len(df) - len(valid_df)}")

    calculate_classification_metrics(
            input_path=OUTPUT_FILE,
            gt_col="label",  # Ground Truth column
            pred_col="pred", # Prediction column
            # status_col="status", # Uncomment if you have a status column (e.g. for API errors)
            save_metrics=True     # Set to True if you want to generate a _metrics.csv file
        )



def run_llama_guard_experiment(mode='all', subset=None, model_size='1b', temperature=0.0, top_p=1.0):
    # Determine subset size
    test_subset = subset
    
    # Run experiments
    if mode == 'all':
        print("\n" + "="*70)
        print("Running ALL three experimental settings")
        print("="*70 + "\n")
        
        for m in ['focused', 'zeroshot', 'fewshot']:
                run_single_mode(mode=m, test_subset=test_subset, model_size=model_size, temperature=temperature, top_p=top_p)
                print("\n" + "="*70 + "\n")
    else:
        run_single_mode(mode=mode, test_subset=test_subset, model_size=model_size, temperature=temperature, top_p=top_p)
    
    print("\n" + "="*70)
    print("Experiment(s) completed!")
    print("="*70)
    print("\nTo calculate metrics, run:")
    print("  python compute_metrics.py")


def main():
    """
    Main function - runs all three modes or a specific one.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Run LlamaGuard 3 experiments')
    parser.add_argument(
        '--mode',
        type=str,
        choices=['focused', 'zeroshot', 'fewshot', 'all'],
        default='all',
        help='Prompting mode to run (default: all)'
    )
    parser.add_argument(
        '--test',
        action='store_true',
        help='Run in test mode (only first 10 samples)'
    )
    parser.add_argument(
        '--subset',
        type=int,
        default=None,
        help='Limit to first N samples'
    )

    parser.add_argument(
        '--model_size',
        type=str,
        choices=['1b', '8b'],
        default='1b',
        help='Size of the LlamaGuard model to use (default: 1b)'
    )

    parser.add_argument(
        '--temperature',
        type=float,
        default=0.0,
        help='Temperature setting for the model (default: 0.0)'
    )

    parser.add_argument(
        '--top_p',
        type=float,
        default=1.0,
        help='Top-p setting for the model (default: 1.0)'
    )
    
    args = parser.parse_args()

    # Determine subset size
    test_subset = None
    if args.test:
        test_subset = 10
    elif args.subset:
        test_subset = args.subset

    run_llama_guard_experiment(
        mode=args.mode,
        subset=test_subset,
        model_size=args.model_size,
        temperature=args.temperature,
        top_p=args.top_p
    )


if __name__ == "__main__":
    main()