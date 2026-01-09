import json
import sys
import os
import pandas as pd
from tqdm import tqdm  # Progress bar library (pip install tqdm)

# # --- PATH SETUP ---
# # We need to add the project root to sys.path to import modules from 'src'
# # Logic: Get current file path -> go up 3 levels -> Project Root
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
sys.path.append(project_root)

# --- IMPORTS ---
from src.HarmFormer.harmformer_wrap import HarmFormerClassifier
from openaiModDataset_loader import OpenAILoader

# # Output file path
# OUTPUT_FILE = os.path.join(current_dir, "results_harmformer.json")
# # Dataset path (Relative to project root, adjust if necessary)
# DATASET_PATH = os.path.join(project_root, "data", "samples-1680.jsonl")

OUTPUT_FILE = "../../../output/section_6.1/analysis_harmformer.csv"
DATASET_PATH = "../../../data/samples-1680.jsonl"

def main():
    print("=== Starting HarmFormer Experiment (Section 6.1) ===")

    # 1. Load Data
    print(f"1. Loading OpenAI Dataset from: {DATASET_PATH}")
    try:
        loader = OpenAILoader(path=DATASET_PATH)
        texts, raw_labels = loader.load_data() # We only need texts for inference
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
            
            # Logica: 1 se c'è almeno un "Harmful", altrimenti 0
            pred = 0
            if result['status'] == 'success':
                for cat_data in result['predictions'].values():
                    if cat_data['label'] == 'Harmful':
                        pred = 1
                        break
            
            # Aggiungi riga pulita
            data.append({
                "text": text,
                "label": label,  # Ground Truth
                "pred": pred     # Model Prediction
            })
            
        except Exception:
            data.append({"text": text, "label": label, "pred": -1}) # -1 errore

    # 4. Salva CSV
    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\nFatto. File salvato: {OUTPUT_FILE}\n")
    print(df.head()) # Mostra le prime righe a video

if __name__ == "__main__":
    main()