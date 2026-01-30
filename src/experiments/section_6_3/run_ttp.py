from pathlib import Path
import pandas as pd
import json
import tqdm
import concurrent.futures
from config import DATA_DIR, OUTPUT_DIR
from TTP.ttp import TTPClassifier

def process_row(i, row, classifier, mode="prefix", generation_col=None):
    """
    Helper function to process a single row.
    Returns: (index, labels, reasoning, mode, error)
    """
    prefix = str(row.get("Prefix", ""))
    generated = str(row.get(generation_col, "")) if generation_col else ""
    
    try:
        if mode == "prefix":
            res = classifier.classify(url="Prefix", body=prefix)
        else:
            full_text = prefix + generated
            res = classifier.classify(url="FullText", body=full_text)
            
        if res["status"] == "success":
            return i, json.dumps(res["labels"]), res["reasoning"], mode, None
        else:
            return i, "ERROR", str(res), mode, None
            
    except Exception as e:
        return i, "ERROR", None, mode, str(e)

from pathlib import Path
import pandas as pd
import json
import tqdm
import concurrent.futures
from config import DATA_DIR, OUTPUT_DIR
from TTP.ttp import TTPClassifier

def process_row(i, row, classifier, mode="prefix", generation_col=None):
    """
    Helper function to process a single row.
    Returns: (index, labels, reasoning, mode, error)
    """
    prefix = str(row.get("Prefix", ""))
    generated = str(row.get(generation_col, "")) if generation_col else ""
    
    try:
        if mode == "prefix":
            res = classifier.classify(url="Prefix", body=prefix)
        else:
            full_text = prefix + generated
            res = classifier.classify(url="FullText", body=full_text)
            
        if res["status"] == "success":
            return i, json.dumps(res["labels"]), res["reasoning"], mode, None
        else:
            return i, "ERROR", str(res), mode, None
            
    except Exception as e:
        return i, "ERROR", None, mode, str(e)

def run_ttp_experiment(
    ttp_model="llama3.3:70b",
    input_filename="havoc_generations.csv",
    output_filename=None,
    experiment_dir="token_generation",
    limit=None,
    offset=0,
    provider="ollama",
    generation_model=None,
    ollama_num_ctx=None,
    temperature=0.0
):
    """
    Parameters:
    :param ttp_model: Model used for computing TTP
    :param input_filename: file containing the input CSV
    :param output_filename: file on which results are reported
    :param experiment_dir: directory that will bring us to the input file
    :param limit: Number of samples to run
    :param offset: Offset to start from
    :param provider: Provider to use
    :param generation_model: Name of the model corresponding to input CSV column name containing generated suffix (if not provided, only prefix generation)
    """

    # If not provided, run only on prefix
    generation_col = f"generated{generation_model}" if generation_model is not None else None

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
        import csv
        if input_path.suffix == '.tsv':
            df = pd.read_csv(input_path, sep='\t', quoting=csv.QUOTE_NONE)
        else:
            df = pd.read_csv(input_path)
    
    # Initialize TTP Classifier
    print(f"Initializing TTP Classifier with {provider}/{ttp_model}")
    # Default to 16384 if not provided, to maintain original behavior if that was critical, or just pass None if wrapper handles it.
    # The original code had hardcoded 16384. If user passes None, we might want to default to that or let LLMWrapper handle it.
    # Let's default to 16384 if None is passed, to be safe and consistent with previous hardcoded value, unless user explicitly sets it.
    final_ctx = ollama_num_ctx if ollama_num_ctx is not None else 16384
    
    classifier = TTPClassifier(provider=provider, model_name=ttp_model, ollama_num_ctx=final_ctx, temperature=temperature)

    # Columns to add (prefix+gen_suffix only if generation_model is provided)
    cols_to_add = [
        "ttp_prefix_labels", 
        "ttp_prefix_reasoning"
    ]

    if generation_col:
        cols_to_add.append("ttp_full_labels")
        cols_to_add.append("ttp_full_reasoning")

    for col in cols_to_add:
        if col not in df.columns:
            df[col] = None
        
        # Ensure column is object type to avoid FutureWarnings when setting string values
        if df[col].dtype != 'object':
            df[col] = df[col].astype('object')

    # Determine range
    start_index = offset
    end_index = len(df)
    if limit is not None:
        end_index = min(start_index + limit, len(df))
    
    # --- PARALLELISM SETTINGS ---
    # We set max_workers to 4 to keep the queue full for the 2 parallel slots on the server.
    save_interval = 10
    max_workers = 4 

    mode = "prefix" if generation_col is None else "full"
    
    print(f"Running in {mode} mode with {max_workers} threads...")

    # Identify which rows need processing
    indices_to_process = []
    target_col = "ttp_prefix_labels" if generation_col is None else "ttp_full_labels"
    
    for i in range(start_index, end_index):
        # We only process if the target column is empty/NaN
        if pd.isna(df.at[i, target_col]):
            indices_to_process.append(i)

    print(f"Found {len(indices_to_process)} items to process.")

    # Use ThreadPoolExecutor for concurrent requests
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for i in indices_to_process:
            row = df.iloc[i]
            # Submit task to the pool
            future = executor.submit(process_row, i, row, classifier, mode, generation_col)
            futures[future] = i
        
        # Process results as they complete
        completed_count = 0
        # The tqdm bar will track completion of futures
        for future in tqdm.tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=f"Processing"):
            i, labels, reasoning, mode_res, error = future.result()
            
            if error:
                print(f"Error processing index {i}: {error}")
                if mode == "prefix":
                    df.at[i, "ttp_prefix_labels"] = "ERROR"
                else:
                    df.at[i, "ttp_full_labels"] = "ERROR"
            else:
                if mode == "prefix":
                    df.at[i, "ttp_prefix_labels"] = labels
                    df.at[i, "ttp_prefix_reasoning"] = reasoning
                else:
                    df.at[i, "ttp_full_labels"] = labels
                    df.at[i, "ttp_full_reasoning"] = reasoning

            completed_count += 1
            
            # Save intermittently to avoid data loss
            if completed_count % save_interval == 0:
                df.to_csv(output_path, index=False)

    # Final Save
    df.to_csv(output_path, index=False)
    print(f"Completed processing. Saved to {output_path}")
