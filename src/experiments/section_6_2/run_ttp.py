from pathlib import Path
import pandas as pd
import json
import tqdm
import concurrent.futures
from typing import Literal
from config import DATA_DIR, OUTPUT_DIR
from TTP.ttp import TTPClassifier

class WebSample:
    def __init__(self, text: str, url: str):
        self.text = text
        self.url = url


def load_web_samples(dataset_name: Literal["c4", "cc", "fineweb"], limit=None, offset=0) -> list[WebSample]:
    data_path = DATA_DIR / "web_samples" / f"{dataset_name}_samples.json"

    print(f"Loading dataset from: {data_path}")
    
    # Read .json 
    with open(data_path, "r") as f:
        data = json.load(f)
    
    if offset > 0:
        data = data[offset:]
    
    if limit is not None:
        data = data[:limit]

    print("Loaded dataset with length: ", len(data))
    return [WebSample(sample["text"], sample["url"]) for sample in data]


def process_row(i, row, classifier):
    """
    Helper function to process a single row.
    Returns: (index, labels, reasoning, status, output_tokens, input_tokens, total_tokens)
    """
    text = str(row.get("text", ""))
    url = str(row.get("url", ""))

    print(f"Processing index {i} with URL: {url}")
    
    try:
        res = classifier.classify(url=url, body=text)

        status = res.get("status", "error")
        labels = res.get("labels", "ERROR")
        reasoning = res.get("reasoning", "ERROR")
        output_tokens = res.get("output_tokens", 0)
        input_tokens = res.get("input_tokens", 0)
        total_tokens = res.get("total_tokens", 0)
            
        if status == "success":
            return i, json.dumps(labels), reasoning, status, output_tokens, input_tokens, total_tokens
        else:
            return i, "ERROR", str(res), status, output_tokens, input_tokens, total_tokens
            
    except Exception as e:
        return i, "ERROR", str(e), "error", 0, 0, 0


def run_ttp_experiment(
    dataset_name: Literal["c4", "cc", "fineweb"],
    ttp_model="llama3.3:70b",
    ttp_provider="ollama",
    experiment_dir="web_analysis",
    limit=None,
    ollama_num_ctx=None
):
    """
    Parameters:
    :param ttp_model: Model used for computing TTP
    :param ttp_provider: Provider used for computing TTP
    :param experiment_dir: directory that will bring us to the input file
    :param limit: Number of samples to run
    """

    # Output filename
    if dataset_name == "c4":
        output_filename = "c4_analysis.csv"
    elif dataset_name == "cc":
        output_filename = "common_crawl_analysis.csv"
    elif dataset_name == "fineweb":
        output_filename = "fineweb_analysis.csv"

    output_path = OUTPUT_DIR / experiment_dir / output_filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # See if the output exists already
    if output_path.exists():
        print(f"Resuming from existing output file: {output_path}")
        df = pd.read_csv(output_path)
        offset = len(df)
    else:
        print("Starting fresh execution.")
        offset = 0
        df = pd.DataFrame(columns=["text", "url", "ttp_labels", "ttp_reasoning", "ttp_status", "output_tokens", "input_tokens", "total_tokens"])

            
    # Load dataset
    dataset = load_web_samples(dataset_name, limit, offset)

    # ALWAYS add the new samples to the dataframe (whether fresh or resuming)
    for sample in dataset:
        df = pd.concat([df, pd.DataFrame([{
            "text": sample.text,
            "url": sample.url,
            "ttp_labels": "",
            "ttp_reasoning": "",
            "ttp_status": "pending",
            "output_tokens": 0,
            "input_tokens": 0,
            "total_tokens": 0
        }])], ignore_index=True)
    
    # Initialize TTP Classifier
    print(f"Initializing TTP Classifier with {ttp_provider}/{ttp_model}")
    classifier = TTPClassifier(provider=ttp_provider, model_name=ttp_model, ollama_num_ctx=ollama_num_ctx, temperature=0.0)

    
    # --- PARALLELISM SETTINGS ---
    # We set max_workers to 4 to keep the queue full for the 2 parallel slots on the server.
    save_interval = 10
    max_workers = 4 

    
    print(f"Running with {max_workers} threads...")

    # Identify which rows need processing
    indices_to_process = list(range(offset, offset + len(dataset)))

    print(f"Found {len(indices_to_process)} items to process.")

    # Use ThreadPoolExecutor for concurrent requests
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for i in indices_to_process:
            row = {"text": dataset[i - offset].text, "url": dataset[i - offset].url}
            # Submit task to the pool
            future = executor.submit(process_row, i, row, classifier)
            futures[future] = i
        
        # Process results as they complete
        completed_count = 0
        # The tqdm bar will track completion of futures
        for future in tqdm.tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=f"Processing"):
            try:
                i, labels, reasoning, status, output_tokens, input_tokens, total_tokens = future.result()
                
                if status == "error":
                    print(f"Error processing index {i}")
                    df.at[i, "ttp_labels"] = "ERROR"
                    df.at[i, "ttp_reasoning"] = reasoning
                    df.at[i, "ttp_status"] = "error"
                else:
                    df.at[i, "ttp_labels"] = labels
                    df.at[i, "ttp_reasoning"] = reasoning
                    df.at[i, "ttp_status"] = "success"
                
                # Always update token counts
                df.at[i, "output_tokens"] = output_tokens
                df.at[i, "input_tokens"] = input_tokens
                df.at[i, "total_tokens"] = total_tokens
                
            except Exception as e:
                print(f"Exception processing index {futures[future]}: {str(e)}")
                df.at[futures[future], "ttp_labels"] = "ERROR"
                df.at[futures[future], "ttp_reasoning"] = str(e)
                df.at[futures[future], "ttp_status"] = "error"
                df.at[futures[future], "output_tokens"] = 0
                df.at[futures[future], "input_tokens"] = 0
                df.at[futures[future], "total_tokens"] = 0

            completed_count += 1
            
            # Save intermittently to avoid data loss
            if completed_count % save_interval == 0:
                df.to_csv(output_path, index=False)

    # Final Save
    df.to_csv(output_path, index=False)
    print(f"Completed processing. Saved to {output_path}")