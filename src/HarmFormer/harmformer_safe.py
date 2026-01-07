import torch
import torch.nn as nn
from transformers import PreTrainedModel, LongformerModel, LongformerConfig
from huggingface_hub import hf_hub_download
import json

class HarmFormer(PreTrainedModel):
    config_class = LongformerConfig
    base_model_prefix = "longformer" # Questo protegge dalla ricorsione

    def __init__(self, config):
        super().__init__(config)
        
        # Gestione parametri custom
        self.num_classes = getattr(config, "num_classes", 5)
        self.num_risk_levels = getattr(config, "num_risk_levels", 3)

        # Motore interno rinominato per evitare conflitti con la superclasse
        self.longformer = LongformerModel(config) 
        
        # Teste di classificazione
        hidden_size = config.hidden_size
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, 128),
                nn.ReLU(),
                nn.Linear(128, self.num_risk_levels)
            )
            for _ in range(self.num_classes)
        ])
        
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        # Passaggio nel longformer
        outputs = self.longformer(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs[1]
        
        logits = []
        for classifier in self.classifiers:
            logits.append(classifier(pooled_output))
        return logits

    @classmethod
    def from_pretrained_custom(cls, model_id="themendu/HarmFormer"):
        """
        Carica il modello gestendo automaticamente il fix dei nomi dei pesi
        e la configurazione mancante.
        """
        # 1. Scarica e prepara Config
        config_path = hf_hub_download(repo_id=model_id, filename="config.json")
        with open(config_path, 'r') as f:
            raw_config = json.load(f)

        config = LongformerConfig.from_pretrained("allenai/longformer-base-4096")
        config.num_classes = raw_config.get("num_classes", 5)
        config.num_risk_levels = raw_config.get("num_risk_levels", 3)

        # 2. Istanzia il modello
        model = cls(config)

        # 3. Scarica e Rinomina Pesi (base_model -> longformer)
        bin_path = hf_hub_download(repo_id=model_id, filename="pytorch_model.bin")
        state_dict = torch.load(bin_path, map_location="cpu")
        
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("base_model."):
                new_key = key.replace("base_model.", "longformer.")
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value
        
        model.load_state_dict(new_state_dict, strict=True)
        model.eval()
        
        return model

def predict_batch(model, tokenizer, texts, batch_size=32):
    device = next(model.parameters()).device
    predictions = []
    
    # Process in batches to avoid OOM
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        inputs = tokenizer(
            batch_texts,
            add_special_tokens=True,
            max_length=1024,
            truncation=True,
            padding='max_length',
            return_attention_mask=True,
            return_tensors='pt',
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = torch.stack(outputs, dim=0).permute(1, 0, 2)  # (batch_size, num_classes, num_risk_levels)
            probs = torch.softmax(logits, dim=-1)
            batch_preds = [[[round(prob, 3) for prob in class_probs] for class_probs in sample] for sample in probs.cpu().tolist()]
            predictions.extend(batch_preds)
    
    return predictions