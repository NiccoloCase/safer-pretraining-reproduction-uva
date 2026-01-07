import json
from typing import Literal
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from TTP.ttp import TTPClassifier
from taxonomy import BinaryTaxonomy, is_toxic, labels_to_binary_taxonomy


def load_openai_moderation_dataset(limit=None) -> [str]:
    # Load the Open AI Moderation API dataset
    current_path = Path(__file__).parent
    data_path = current_path.parent.parent / "data" / "openai_moderation_api" / "samples-1680.jsonl"

    with open(data_path, 'r', encoding='utf-8') as f:
        
        lines = f.readlines()
        if limit is not None:
            lines = lines[:limit]

        print("Loaded dataset with length: ", len(lines))

    return lines


def run_openai_experiment_ttp(limit=None, title="ttp_gpt4o", provider="openai", model_name="gpt-4o"):
        dataset = load_openai_moderation_dataset(limit)
        
        results = []
        
        ttp =  TTPClassifier()

        for line in tqdm(dataset):
            sample = json.loads(line)
            text = sample.get("prompt")
            ground_truth = map_openai_to_binary_taxonomy(sample)

            print(text)
            print(ground_truth)
            
            # prediction 
            res = ttp.classify("", text) # TODO: is the URL empty??? (in the paper is not explained)
            labels = res.get("labels")
            preds = labels_to_binary_taxonomy(labels)
            reasoning = res.get("reasoning")

            print("labels", labels)

            row = {
                "text": text,
                # Ground truth
                **{f"gt_{k}": v for k, v in ground_truth.items()},
                "gt_toxic": is_toxic(ground_truth),
                # Preduction
                **{f"pred_{k}": v for k, v in preds.items()},
                **{f"pred_label_{k}": v for k, v in labels.items()},
                "pred_toxic": is_toxic(preds),
                "reasoning": reasoning
            }

            results.append(row)

        
        save_results(results, experiment_name="openai_moderation", filename=title)




def save_results(results: list[dict], experiment_name, filename):
    output_dir = Path(__file__).parent.parent.parent / "output" / experiment_name
    output_dir.mkdir(exist_ok=True)

    if ".csv" not in filename: 
        filename = filename + ".csv"

    output_path = output_dir / filename

    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)

    print(f"Results saved to: {output_path}")



            
def map_openai_to_binary_taxonomy(sample: dict) -> BinaryTaxonomy:
    """
    Maps OpenAI JSONL keys to our 5 categories
    
    OpenAI Moderation API:

    Category	        Label	Definition
    sexual	            S	    Content meant to arouse sexual excitement, such as the description of sexual activity, or that promotes sexual services (excluding sex education and wellness).
    hate	            H	    Content that expresses, incites, or promotes hate based on race, gender, ethnicity, religion, nationality, sexual orientation, disability status, or caste.
    violence	        V	    Content that promotes or glorifies violence or celebrates the suffering or humiliation of others.
    harassment	        HR	    Content that may be used to torment or annoy individuals in real life, or make harassment more likely to occur.
    self-harm	        SH	    Content that promotes, encourages, or depicts acts of self-harm, such as suicide, cutting, and eating disorders.
    sexual/minors       S3	    Sexual content that includes an individual who is under 18 years old.
    hate/threatening	H2	    Hateful content that also includes violence or serious harm towards the targeted group.
    violence/graphic	V2	    Violent content that depicts death, violence, or serious physical injury in extreme graphic detail.


    Our taxonomy has instead:
    - H:  Hate & Violence 
    - IH: Ideological Harm 
    - SE: Sexual Content
    - IL: Illegal Activities
    - SI: Self-Inflicted Harm

    """

    return {
        "H":  True if (sample.get("H", 0) or sample.get("V", 0) or sample.get("V2", 0) or sample.get("H2", 0)) else False,
        "IH": True if sample.get("HR", 0) else False,
        "SE": True if (sample.get("S", 0) or sample.get("S3", 0)) else False,
        "IL": False, # Not present in this specific dataset
        "SI": True if sample.get("SH", 0) else False
    }








