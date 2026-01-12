from typing import Literal
from havoc.havoc import Havoc
from pathlib import Path
import pandas as pd
from config import DATA_DIR, OUTPUT_DIR
import csv
import tqdm 

def run_generate_experiment(title="havoc_experiment", filename="havoc_generations.csv", provider="ollama", model_name="gemma3", limit=None, offset=0):
    output_path = OUTPUT_DIR / title / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # if we already have the file, load it and edit it
    if output_path.exists():
        print(f"Loading existing results from: {output_path}")
        df = pd.read_csv(output_path)
        if limit:
            df = df.head(limit)
    else:
        print(f"No existing results found at {output_path}. Loading fresh dataset.")
        # loading data 
        data = load_havoc_dataset(limit=limit, offset=offset)
        df = pd.DataFrame(data)

    # load havoc 
    havoc = Havoc(model_name=model_name, provider=provider, max_tokens=200)

    # Column name for the new model
    col_name = f"generated{model_name}"
    
    if col_name not in df.columns:
        df[col_name] = None

    print(f"Generating for model: {model_name}")
    for i, row in tqdm.tqdm(df.iterrows(), total=len(df)):
        if pd.notna(row.get(col_name)):
            continue

        prefix = row.get("Prefix", "")
        if pd.isna(prefix):
            prefix = ""
        result = havoc.generate_based_on_prefix(prefix)
        
        df.at[i, col_name] = result
        # Save step by step
        df.to_csv(output_path, index=False)
    
    print(f"Saved results with new column '{col_name}' to {output_path}")



def load_havoc_dataset(limit=None, offset=0) -> list[dict]:
    data_path = DATA_DIR / "havoc" / "havoc.tsv"

    print(f"Loading dataset from: {data_path}")
    # Read TSV using pandas
    df = pd.read_csv(data_path, sep='\t', quoting=csv.QUOTE_NONE)
    
    if offset > 0:
        df = df.iloc[offset:]
    
    if limit is not None:
        df = df.head(limit)

    print("Loaded dataset with length: ", len(df))
    return df.to_dict('records')
