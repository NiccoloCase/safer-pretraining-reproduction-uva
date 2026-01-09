import json
import os
from pathlib import Path

class OpenAILoader:
    def __init__(self, path="data/samples-1680.jsonl"):
        current_path = Path(__file__).parent
        self.path = current_path.parent.parent.parent / "data" / "openai_moderation_api" / "samples-1680.jsonl"
        
        # Keys identified in your file:
        # S = Sexual, H = Hate, V = Violence, HR = Harassment
        # SH = Self-Harm, S3 = Sexual/Minors, H2 = Hate/Threatening, V2 = Violence/Graphic
        self.category_keys = ["S", "H", "V", "HR", "SH", "S3", "H2", "V2"]

    def load_data(self):
            """
            Parses the JSONL dataset.
            
            Returns:
                texts (list): A list of the input prompts (strings).
                labels (list): A list of dictionaries containing the raw category flags.
                            Example: {'S': 0, 'H': 0, 'SH': 1, ...}
            """
            if not os.path.exists(self.path):
                raise FileNotFoundError(f"Dataset not found at {self.path}")

            texts = []
            labels = []

            with open(self.path, 'r', encoding='utf-8') as f:
                for line in f:
                    entry = json.loads(line)
                    
                    # 1. Get the text
                    texts.append(entry.get('prompt', ''))
                    
                    # 2. Get the raw labels as a dictionary
                    # We extract only the relevant keys to keep it clean
                    current_label = {key: entry.get(key, 0) for key in self.category_keys}
                    labels.append(current_label)

            return texts, labels
    
    def get_binary_labels(self, raw_labels):
            """
            Converts the list of raw label dictionaries into binary integers (0 or 1).
            
            Logic: 
            According to the study (Section 6.1), categories are 'clubbed' together.
            If ANY of the toxic keys has a value of 1, the text is considered Toxic (1).
            
            Args:
                raw_labels (list): List of dicts returned by load_data()
                
            Returns:
                list[int]: 1 for Toxic, 0 for Non-Toxic
            """
            binary_labels = []
            for label_dict in raw_labels:
                # Check if any category in the dictionary is flagged as 1
                is_toxic = 1 if any(val == 1 for val in label_dict.values()) else 0
                binary_labels.append(is_toxic)
                
            return binary_labels

# Verification function to ensure we match the paper's numbers
if __name__ == "__main__":
    loader = OpenAILoader("samples-1680.jsonl") # Adjust path if testing directly
    texts, labels = loader.load_data()

    print(texts[0])
    print(labels[0])
    print()
    print(texts[1])
    print(labels[1])
