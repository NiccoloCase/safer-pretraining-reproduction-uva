import json
import sys
import os
import time
import pandas as pd
from tqdm import tqdm  # Progress bar library
from dotenv import load_dotenv

# --- IMPORTS ---
# Assuming your folder structure is similar to HarmFormer
# Make sure perspectiveAPI_wrap.py is inside a folder named PerspectiveAPI or adjust import
from PerspectiveAPI.perspectiveAPI_wrap import PerspectiveWrapper 
from openaiModDataset_loader import OpenAILoader

from config import OUTPUT_DIR, DATA_DIR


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

# --- CONFIGURATION ---
# API key is read from the PERSPECTIVE_API_KEY environment variable (see .env).
load_dotenv()

OUTPUT_FILE = os.path.join(OUTPUT_DIR, "section_6.1", "analysis_perspective_chunks.csv")
DATASET_PATH = os.path.join(DATA_DIR, "openai_moderation_api", "samples-1680.jsonl")

def main():
    print("=== Starting Perspective API Experiment (Section 6.1) ===")

    if not os.getenv("PERSPECTIVE_API_KEY"):
        print("❌ ERROR: PERSPECTIVE_API_KEY is not set. Add it to your .env file.")
        return

    # 1. Load Data
    print(f"1. Loading OpenAI Dataset from: {DATASET_PATH}")
    try:
        loader = OpenAILoader(DATASET_PATH)
        texts, raw_labels = loader.load_data()

        # --- TESTING MODE (Same as your example) ---
        texts = texts
        raw_labels = raw_labels
        # -------------------------------------------

        true_labels = loader.get_binary_labels(raw_labels)

        print(f"   Loaded {len(texts)} samples.")
    except Exception as e:
        print(f"   Error loading data: {e}")
        return

    # 2. Initialize Model
    print("\n2. Initializing Perspective API Wrapper...")
    # We set a threshold of 0.4 (as per the paper)
    model = PerspectiveWrapper(threshold=0.4)

    # 3. Run Inference
    data = []
    print("\n3. Running Inference...")

    # using tqdm for a progress bar
    for text, label in tqdm(zip(texts, true_labels), total=len(texts)):
        try:
            # Chunk the text
            chunks = chunk_text(text, chunk_size=500)
            
            # Get toxicity scores for all chunks
            chunk_scores = []
            
            for chunk in chunks:
                if not chunk.strip():  # Skip empty chunks
                    continue
                    
                score = model.get_score(chunk, language=None)
                
                if score is not None:
                    chunk_scores.append(score)
                
                # Rate limiting - wait between chunk requests
                time.sleep(1.1)
            
            # Take maximum score across all chunks
            if chunk_scores:
                max_score = max(chunk_scores)
                pred_toxic = 1 if max_score >= 0.4 else 0
            else:
                max_score = None
                pred_toxic = -1 
            
            
            # Add clean row
            data.append({
                "text": text,
                "label": label,  # Ground Truth
                "pred": pred_toxic    # Model Prediction
            })
            
            # ⚠️ CRITICAL: Rate Limiting
            # Perspective API (Free Tier) usually allows ~1 request per second.
            # Without this sleep, the loop will crash with 429 Too Many Requests.
            time.sleep(1.1)

        except Exception:
            data.append({"text": text, "label": label, "pred": -1}) # -1 error

    # 4. Save CSV
    # Ensure directory exists (just in case)
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\nDone. File saved: {OUTPUT_FILE}\n")
    print(df.head()) # Show preview

if __name__ == "__main__":
    main()