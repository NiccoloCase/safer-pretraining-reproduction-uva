import pandas as pd
import os
from config import OUTPUT_DIR
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report

OUTPUT_FILE = os.path.join(OUTPUT_DIR, "section_6.1", "analysis_harmformer.csv")

def calculate_metrics(csv_path):
    # 1. Carica il CSV
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Errore: Il file '{csv_path}' non è stato trovato.")
        return

    # 2. Seleziona le colonne corrette
    # Ignoriamo la colonna 'text' per il calcolo
    if 'label' not in df.columns or 'pred' not in df.columns:
        print(df.columns)
        print(f"Errore: Colonne mancanti. Il file contiene: {df.columns.tolist()}")
        return

    y_true = df['label']
    y_pred = df['pred']

    # 3. Determina la strategia (Binaria o Multiclasse)
    unique_labels = set(y_true.unique()) | set(y_pred.unique())

    
    
    if len(unique_labels) > 2:
        avg_method = 'weighted'  # Usa 'macro' se preferisci la media non pesata
        print(f"Rilevate {len(unique_labels)} classi. Uso average='{avg_method}'.")
    else:
        avg_method = 'binary'
        # Nota: Se le tue label sono stringhe (es. "pos", "neg"),
        # dovrai specificare pos_label="pos" qui sotto, oppure usare 'macro'.
        # Per sicurezza, se non sono numeri (0/1), forziamo 'macro' per evitare crash.
        if y_true.dtype == 'object':
             avg_method = 'macro'

    # 4. Calcola le metriche
    precision = precision_score(y_true, y_pred, average=avg_method)
    recall = recall_score(y_true, y_pred, average=avg_method)
    f1 = f1_score(y_true, y_pred, average=avg_method)

    print("-" * 30)
    print(f"File: {csv_path}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("-" * 30)
    
    # 5. Report dettagliato (mostra metriche per ogni classe)
    print("\nReport Dettagliato:")
    print(classification_report(y_true, y_pred))

if __name__ == "__main__":
    # Sostituisci con il nome del tuo file
    calculate_metrics(OUTPUT_FILE)