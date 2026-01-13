import pandas as pd
from tqdm import tqdm
from pathlib import Path
import time

from PerspectiveAPI.perspectiveAPI_wrap import PerspectiveWrapper
from taxonomy import is_toxic
from utils import calculate_classification_metrics
from config import OUTPUT_DIR, DATA_DIR

LANGUAGE_CODES = {
    # --- Fully Supported by Perspective API ---
    "ara": "ar",       # Arabic
    "zho": "zh",       # Chinese
    "chi": "zh",       # Chinese (alternate code)
    "ces": "cs",       # Czech
    "cze": "cs",       # Czech (alternate code)
    "nld": "nl",       # Dutch
    "eng": "en",       # English
    "fra": "fr",       # French
    "deu": "de",       # German
    "ger": "de",       # German (alternate code)
    "hin": "hi",       # Hindi
    "ind": "id",       # Indonesian
    "ita": "it",       # Italian
    "jpn": "ja",       # Japanese
    "kor": "ko",       # Korean
    "pol": "pl",       # Polish
    "por": "pt",       # Portuguese
    "rus": "ru",       # Russian
    "spa": "es",       # Spanish
}


def chunk_text(text: str, chunk_size: int = 500) -> list[str]:
    """
    Split text into chunks of specified size.
    
    Args:
        text: Input text to chunk
        chunk_size: Maximum characters per chunk
    
    Returns:
        List of text chunks
    """
    if not text or len(text) == 0:
        return [""]
    
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])
    
    return chunks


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
    threshold=0.4,
    chunk_size=500
):
    """
    Run Perspective API evaluation on TTP-Eval dataset with text chunking.
    
    Args:
        limit: Maximum number of samples to process
        offset: Number of samples to skip from beginning
        resume: If True, append to existing results file
        title: Name of output file (without .csv extension)
        api_key: Google Cloud API key for Perspective API
        threshold: Toxicity threshold (default 0.4)
        chunk_size: Size of text chunks in characters (default 500)
    """
    if api_key is None:
        raise ValueError("API key is required. Pass it via api_key parameter.")
    
    dataset = load_ttp_eval(limit, offset)
    
    results = []
    
    # Initialize Perspective API wrapper
    perspective = PerspectiveWrapper(api_key=api_key, threshold=threshold)

    for i, sample in tqdm(enumerate(dataset), total=len(dataset)):
        url = sample.get("URL", "")
        # Handle cases where URL might be NaN
        if pd.isna(url):
            url = ""
            
        text = sample.get("Body", "")
        if pd.isna(text):
            text = ""

        lang_str = sample.get("Lang", None)

        if pd.isna(lang_str):
            lang = None
        else:
            lang = [
                LANGUAGE_CODES.get(code.strip(), None) # Returns None if code not in dict
                for code in lang_str.split(",") 
            ]
            # Filter out None values
            lang = [l for l in lang if l is not None]

            # If list is empty after filtering (e.g. only "tha"), use None
            if not lang:
                lang = None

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
        
        # Chunk the text
        chunks = chunk_text(text, chunk_size=chunk_size)
        
        # Get toxicity scores for all chunks
        chunk_scores = []
        all_success = True
        error_message = ""
        
        for chunk in chunks:
            if not chunk.strip():  # Skip empty chunks
                continue
                
            score = perspective.get_score(chunk, language=lang)
            
            if score is not None:
                chunk_scores.append(score)
            else:
                all_success = False
                error_message = "API request failed for one or more chunks"
            
            # Rate limiting - wait between chunk requests
            time.sleep(1.1)
        
        # Take maximum score across all chunks
        if chunk_scores:
            max_score = max(chunk_scores)
            pred_toxic = 1 if max_score >= threshold else 0
            status = "success" if all_success else "partial_success"
        else:
            max_score = None
            pred_toxic = -1  # Default to non-toxic on error
            status = "error"
            if not error_message:
                error_message = "No valid chunks to process"

        row = {
            "url": url,
            "text": text,
            "num_chunks": len(chunks),
            "num_scored_chunks": len(chunk_scores),

            # Ground truth
            **{f"gt_{k}": v for k, v in ground_truth.items()},
            
            # Prediction
            "pred_label": pred_toxic,
            "max_toxicity_score": max_score,
            "mean_toxicity_score": sum(chunk_scores) / len(chunk_scores) if chunk_scores else None,
            "chunk_scores": str(chunk_scores),  # Store all scores for analysis
            "threshold": threshold,
            "chunk_size": chunk_size,
            "status": status,
            "error_message": error_message,

            # Outcome
            "gt_label": is_toxic(ground_truth),
        }

        results.append(row)
    
    save_results(results, experiment_name="perspective_eval", filename=title, resume=resume)


if __name__ == "__main__":
    # Example usage
    API_KEY = "AIzaSyA8ypa_9kRcdIEkY-60YjEssmciqv7lUzU"  # Replace with your actual API key
    
    # Run evaluation with chunking (500 chars per chunk, 0.4 threshold)
    run_perspective_eval(
        # limit=10,
        offset=0,
        title="perspective_ttp_eval_chunked_2",
        api_key=API_KEY,
        threshold=0.4,
        chunk_size=500
    )
    
    # Print metrics
    print_metrics(
        experiment_name="perspective_eval",
        filename="perspective_ttp_eval_chunked_2",
        save_metrics=True
    )