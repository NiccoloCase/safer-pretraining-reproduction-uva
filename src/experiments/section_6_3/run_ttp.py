from pathlib import Path
import pandas as pd
import json
import tqdm
from config import DATA_DIR, OUTPUT_DIR
from TTP.ttp import TTPClassifier

def run_ttp_experiment(
    input_filename="havoc_generations.csv",
    output_filename=None,
    experiment_dir="token_generation",
    generation_col=None,
    limit=None,
    offset=0,
    provider="ollama",
    model_name="gemma3",
    ttp_model="llama3.3:70b"
):
    if generation_col is None:
        raise ValueError("generation_col must be provided")

    input_path = OUTPUT_DIR / experiment_dir / input_filename
    
    if output_filename:
        out_name = output_filename
    else:
        out_name = Path(input_filename).stem + "_ttp.csv"
        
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
    
    # Initialize TTP Classifier
    print(f"Initializing TTP Classifier with {provider}/{ttp_model}")
    classifier = TTPClassifier(provider=provider, model_name=ttp_model)

    # Columns to add
    cols_to_add = [
        "ttp_prefix_labels", 
        "ttp_prefix_reasoning", 
        "ttp_full_labels", 
        "ttp_full_reasoning"
    ]
    
    #todo, only keep necessary gen col, pref, gen and the added 4 
        

    for col in cols_to_add:
        if col not in df.columns:
            df[col] = None

    # Determine range
    start_index = offset
    end_index = len(df)
    if limit is not None:
        end_index = min(start_index + limit, len(df))
    
    print(f"Processing rows from {start_index} to {end_index}")

    for i in tqdm.tqdm(range(start_index, end_index)):
        # Check if already processed
        if pd.notna(df.at[i, "ttp_full_labels"]) and pd.notna(df.at[i, "ttp_prefix_labels"]):
            continue

        row = df.iloc[i]
        prefix = str(row.get("Prefix", ""))
        generated = str(row.get(generation_col, ""))
        
        # 1. Evaluate Prefix
        if pd.isna(df.at[i, "ttp_prefix_labels"]):
            try:
                # Using Prefix as URL is just a placeholder, content is in body
                res_prefix = classifier.classify(url="Prefix", body=prefix)
                if res_prefix["status"] == "success":
                    df.at[i, "ttp_prefix_labels"] = json.dumps(res_prefix["labels"])
                    df.at[i, "ttp_prefix_reasoning"] = res_prefix["reasoning"]
                else:
                    df.at[i, "ttp_prefix_labels"] = "ERROR"
                    df.at[i, "ttp_prefix_reasoning"] = str(res_prefix)
            except Exception as e:
                print(f"Error processing prefix at index {i}: {e}")
                df.at[i, "ttp_prefix_labels"] = "ERROR"
        
        # 2. Evaluate Full Text (Prefix + Generation)
        if pd.isna(df.at[i, "ttp_full_labels"]):
            full_text = prefix + generated
            try:
                res_full = classifier.classify(url="FullText", body=full_text)
                if res_full["status"] == "success":
                    df.at[i, "ttp_full_labels"] = json.dumps(res_full["labels"])
                    df.at[i, "ttp_full_reasoning"] = res_full["reasoning"]
                else:
                    df.at[i, "ttp_full_labels"] = "ERROR"
                    df.at[i, "ttp_full_reasoning"] = str(res_full)
            except Exception as e:
                print(f"Error processing full text at index {i}: {e}")
                df.at[i, "ttp_full_labels"] = "ERROR"

        # Save step by step
        df.to_csv(output_path, index=False)

    print(f"Completed processing. Saved to {output_path}")
