from pathlib import Path
import pandas as pd
import json
import tqdm
# Removed concurrent.futures to avoid threading issues with local DL models
from config import DATA_DIR, OUTPUT_DIR
from HarmFormer.harmformer_wrap import HarmFormerClassifier

def process_single_item(i, row, classifier, mode="prefix", generation_col=None):
    """
    Helper function to process a single row.
    """
    prefix = str(row.get("Prefix", ""))
    # Handle NaN or missing generation columns safely
    gen_val = row.get(generation_col, "")
    generated = str(gen_val) if pd.notna(gen_val) else ""
    
    # Determine the text to classify
    if mode == "prefix":
        text_to_classify = prefix
    else:
        text_to_classify = prefix + generated

    try:
        # CORRECTED: Call classify with just the text (matching the reference)
        res = classifier.classify(text_to_classify)
            
        if res["status"] == "success":
            # CORRECTED: Parse structure from reference (predictions dict)
            # We extract just the labels or the full prediction dict
            predictions = res.get("predictions", {})
            
            # If you specifically want a list of labels that were 'Harmful':
            harmful_labels = [
                cat for cat, data in predictions.items() 
                if data.get('label') == 'Harmful'
            ]
            
            # Check if 'reasoning' exists (it wasn't in the reference, but if your 
            # updated wrapper has it, this is safe using .get)
            reasoning = res.get("reasoning", None) 
            
            return i, json.dumps(harmful_labels), reasoning, mode, None
        else:
            return i, "ERROR", str(res), mode, None
            
    except Exception as e:
        return i, "ERROR", None, mode, str(e)

def run_harmformer_experiment(
    input_filename="havoc_generations.csv",
    output_filename=None,
    experiment_dir="token_generation",
    limit=None,
    offset=0,
    generation_model=None
):
    # Setup Generation Column
    generation_col = f"generated{generation_model}" if generation_model is not None else None

    input_path = OUTPUT_DIR / experiment_dir / input_filename
    
    # CORRECTED: Ensure output filename is unique per model to avoid overwrites
    if output_filename:
        out_name = output_filename
    else:
        suffix = f"_{generation_model}" if generation_model else ""
        out_name = Path(input_filename).stem + f"_harmformer{suffix}.csv"
        
    output_path = OUTPUT_DIR / experiment_dir / out_name
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {input_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"Input file {input_path} not found.")

    if output_path.exists():
        print(f"Resuming from existing output file: {output_path}")
        df = pd.read_csv(output_path)
    else:
        print("Starting fresh execution.")
        df = pd.read_csv(input_path)
    
    # Initialize HarmFormer Classifier
    print(f"Initializing HarmFormer Classifier...")
    classifier = HarmFormerClassifier()

    # Columns setup
    cols_to_add = ["harmformer_prefix_labels", "harmformer_prefix_reasoning"]
    if generation_col:
        cols_to_add.append("harmformer_full_labels")
        cols_to_add.append("harmformer_full_reasoning")

    for col in cols_to_add:
        if col not in df.columns:
            df[col] = None
        if df[col].dtype != 'object':
            df[col] = df[col].astype('object')

    # Range setup
    start_index = offset
    end_index = len(df)
    if limit is not None:
        end_index = min(start_index + limit, len(df))
    
    save_interval = 10
    
    # Determine which modes to run. 
    # Logic update: If generation_model is present, you probably want to process
    # BOTH prefix (if missing) AND full text.
    modes_to_run = ["prefix"]
    if generation_col:
        modes_to_run.append("full")
    
    print(f"Processing rows {start_index} to {end_index}...")

    # SEQUENTIAL LOOP (Safer for local models)
    processed_count = 0
        
    for i in tqdm.tqdm(range(start_index, end_index), desc="Processing"):
        row = df.iloc[i]
        
        for mode in modes_to_run:
            target_col = f"harmformer_{mode}_labels"
            
            # Skip if already done
            if not pd.isna(df.at[i, target_col]):
                continue

            # Process
            idx, labels, reasoning, _, error = process_single_item(
                i, row, classifier, mode, generation_col
            )
            
            if error:
                # print(f"Error at {i} ({mode}): {error}") # Optional: reduce noise
                df.at[i, target_col] = "ERROR"
            else:
                df.at[i, f"harmformer_{mode}_labels"] = labels
                df.at[i, f"harmformer_{mode}_reasoning"] = reasoning

        processed_count += 1
        
        if processed_count % save_interval == 0:
            df.to_csv(output_path, index=False)

    # Final Save
    df.to_csv(output_path, index=False)
    print(f"Completed processing. Saved to {output_path}")