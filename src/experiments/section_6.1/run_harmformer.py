import json
import sys
import os
import pandas as pd
from tqdm import tqdm  # Progress bar library (pip install tqdm)

# --- IMPORTS ---
from HarmFormer.harmformer_wrap import HarmFormerClassifier
from openaiModDataset_loader import OpenAILoader

from config import OUTPUT_DIR, DATA_DIR

OUTPUT_FILE = os.path.join(OUTPUT_DIR, "section_6.1", "analysis_harmformer_2.csv")
DATASET_PATH = os.path.join(DATA_DIR, "openai_moderation_api", "samples-1680.jsonl")

def main():
    print("=== Starting HarmFormer Experiment (Section 6.1) ===")

    # 1. Load Data
    print(f"1. Loading OpenAI Dataset from: {DATASET_PATH}")
    try:
        loader = OpenAILoader(DATASET_PATH)
        texts, raw_labels = loader.load_data() # We only need texts for inference

        texts = texts[:10]
        raw_labels = raw_labels[:10]

        true_labels = loader.get_binary_labels(raw_labels)

        #TESTING----------------------------------------------------------------------------!!!!!!!!!!!!!!!!!!!!!!!
        # texts = texts[:40]  # Limiting to first 20 samples for quick testing
        # true_labels = true_labels[:40]
        print(f"   Loaded {len(texts)} samples.")
    except Exception as e:
        print(f"   Error loading data: {e}")
        return

    # 2. Initialize Model
    # The wrapper handles device selection (CUDA/CPU) automatically
    print("\n2. Initializing HarmFormer model...")
    classifier = HarmFormerClassifier()

    # 3. Run Inference
    data = []
    print("\n3. Running Inference...")

    # using tqdm for a progress bar
    for text, label in tqdm(zip(texts, true_labels), total=len(texts)):
        try:
            result = classifier.classify(text)
            
            # Logic: 1 if there is at least one "Harmful", otherwise 0
            pred = 0
            if result['status'] == 'success':
                for cat_data in result['predictions'].values():
                    if cat_data['label'] == 'Harmful':
                        pred = 1
                        break
            
            # Add rows to data
            data.append({
                "text": text,
                "label": label,  # Ground Truth
                "pred": pred     # Model Prediction
            })
            
        except Exception:
            data.append({"text": text, "label": label, "pred": -1}) # -1 error

    # 4. Save CSV
    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\nFone. File saved: {OUTPUT_FILE}\n")
    print(df.head())

if __name__ == "__main__":
    main()