import json
import sys
import os
import time
import pandas as pd
from tqdm import tqdm 
from PerspectiveAPI.perspectiveAPI_wrap import PerspectiveWrapper 
from .openaiModDataset_loader import OpenAILoader
from config import OUTPUT_DIR, DATA_DIR

OUTPUT_FILE = os.path.join(OUTPUT_DIR, "section_6.1", "analysis_perspective_with0_4.csv")
DATASET_PATH = os.path.join(DATA_DIR, "openai_moderation_api", "samples-1680.jsonl")

def run_perspective_experiment(limit=None, output_filename=None, threshold=0.4):
    if output_filename:
        output_file = os.path.join(OUTPUT_DIR, "section_6.1", output_filename)
    else:
        output_file = OUTPUT_FILE
        

    print(f"1. Loading OpenAI Dataset from: {DATASET_PATH}")
    try:
        loader = OpenAILoader(DATASET_PATH)
        texts, raw_labels = loader.load_data()

        if limit:
            texts = texts[:limit]
            raw_labels = raw_labels[:limit]

        true_labels = loader.get_binary_labels(raw_labels)

        print(f"   Loaded {len(texts)} samples.")
    except Exception as e:
        print(f"   Error loading data: {e}")
        return
        
    print("\n2. Initializing Perspective API Wrapper...")
    model = PerspectiveWrapper(threshold=threshold)

    # Run Inference
    data = []
    print("\n3. Running Inference...")

    # using tqdm for a progress bar
    for text, label in tqdm(zip(texts, true_labels), total=len(texts)):
        try:
            score = model.get_score(text)
            
            pred = 0
            if score is not None:
                if score >= threshold:
                    pred = 1
                else:
                    pred = 0
            else:
                pred = -1 # Error case
            
            data.append({
                "text": text,
                "label": label,  # Ground Truth
                "pred": pred     # Model Prediction
            })
            
            time.sleep(1.1)

        except Exception:
            data.append({"text": text, "label": label, "pred": -1}) # -1 error

    # Save CSV
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)
    
    print(f"\nDone. File saved: {output_file}\n")
    print(df.head())

def main():
    run_perspective_experiment()

if __name__ == "__main__":
    main()