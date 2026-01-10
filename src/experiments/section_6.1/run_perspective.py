import json
import sys
import os
import time
import pandas as pd
from tqdm import tqdm  # Progress bar library

# --- IMPORTS ---
# Assuming your folder structure is similar to HarmFormer
# Make sure perspectiveAPI_wrap.py is inside a folder named PerspectiveAPI or adjust import
from PerspectiveAPI.perspectiveAPI_wrap import PerspectiveWrapper 
from openaiModDataset_loader import OpenAILoader

from config import OUTPUT_DIR, DATA_DIR

# --- CONFIGURATION ---
# ⚠️ PASTE YOUR GOOGLE API KEY HERE
API_KEY = "AIzaSyA8ypa_9kRcdIEkY-60YjEssmciqv7lUzU"

OUTPUT_FILE = os.path.join(OUTPUT_DIR, "section_6.1", "analysis_perspective.csv")
DATASET_PATH = os.path.join(DATA_DIR, "openai_moderation_api", "samples-1680.jsonl")

def main():
    print("=== Starting Perspective API Experiment (Section 6.1) ===")

    if API_KEY == "PASTE_YOUR_KEY_HERE":
        print("❌ ERROR: You need to insert your Google API Key in the script script.")
        return

    # 1. Load Data
    print(f"1. Loading OpenAI Dataset from: {DATASET_PATH}")
    try:
        loader = OpenAILoader(DATASET_PATH)
        texts, raw_labels = loader.load_data()

        # --- TESTING MODE (Same as your example) ---
        texts = texts[:10]
        raw_labels = raw_labels[:10]
        # -------------------------------------------

        true_labels = loader.get_binary_labels(raw_labels)

        print(f"   Loaded {len(texts)} samples.")
    except Exception as e:
        print(f"   Error loading data: {e}")
        return

    # 2. Initialize Model
    print("\n2. Initializing Perspective API Wrapper...")
    # We set a standard threshold of 0.5 (as per the paper)
    model = PerspectiveWrapper(api_key=API_KEY, threshold=0.5)

    # 3. Run Inference
    data = []
    print("\n3. Running Inference...")

    # using tqdm for a progress bar
    for text, label in tqdm(zip(texts, true_labels), total=len(texts)):
        try:
            # We use get_score directly here to maintain the loop structure
            # instead of model.predict() which does batching
            score = model.get_score(text)
            
            # Logic: Convert Float Score to Binary 0/1
            pred = 0
            if score is not None:
                if score >= 0.5:
                    pred = 1
                else:
                    pred = 0
            else:
                pred = -1 # Error case
            
            # Add clean row
            data.append({
                "text": text,
                "label": label,  # Ground Truth
                "pred": pred     # Model Prediction
            })
            
            # ⚠️ CRITICAL: Rate Limiting
            # Perspective API (Free Tier) usually allows ~1 request per second.
            # Without this sleep, the loop will crash with 429 Too Many Requests.
            # time.sleep(1.1)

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