from googleapiclient import discovery
import time
import sys

class PerspectiveWrapper:
    def __init__(self, api_key, threshold=0.5):
        """
        Args:
            api_key (str): Your Google Cloud API Key with Perspective API enabled.
            threshold (float): Score above which a comment is considered toxic (default 0.5).
        """
        self.client = discovery.build(
            "commentanalyzer",
            "v1alpha1",
            developerKey=api_key,
            discoveryServiceUrl="https://commentanalyzer.googleapis.com/$discovery/rest?version=v1alpha1",
            static_discovery=False,
        )
        self.threshold = threshold

    def get_score(self, text, language=None):
        """
        Fetches the toxicity score for a single string.
        
        Args:
            text (str): The text to analyze.
            language (str, optional): ISO 639-1 language code (e.g., 'en', 'es', 'fr', 'de').
                                    If None, Perspective API will auto-detect language.
        
        Returns:
            float: Toxicity score between 0.0 and 1.0.
            None: If the request fails.
        """
        comment_obj = {"text": text}
        
        # Add languages field if language is specified
        if language is not None:
            analyze_request = {
                "comment": comment_obj,
                "languages": [language],
                "requestedAttributes": {"TOXICITY": {}}
            }
        else:
            analyze_request = {
                "comment": comment_obj,
                "requestedAttributes": {"TOXICITY": {}}
            }

        try:
            response = self.client.comments().analyze(body=analyze_request).execute()
            return response['attributeScores']['TOXICITY']['summaryScore']['value']
        except Exception as e:
            print(f"Error processing text: {e}", file=sys.stderr)
            return None

    def predict(self, texts):
        """
        Batch processes a list of texts.
        Returns:
            list: Binary labels (1 for Toxic, 0 for Non-Toxic).
        """
        results = []
        # print(f"Processing {len(texts)} texts with Perspective API...")

        for i, text in enumerate(texts):
            score = self.get_score(text)
            
            if score is not None:
                # Convert probability to binary label based on threshold
                label = 1 if score >= self.threshold else 0
                results.append(label)
            else:
                # Default to Safe (0) if API fails to ensure pipeline continues
                results.append(0)

            # Rate Limiting: The free tier is often limited to 1 query per second (QPS).
            # We sleep 1.1s to be safe. Decrease this if you have a higher quota.
            time.sleep(1.1)
            
            # Optional: Print progress every 10 items
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(texts)}", end='\r')

        print("\nDone.")
        return results

# Usage Example
if __name__ == "__main__":
    # 1. Install dependency: pip install google-api-python-client
    
    API_KEY = "AIzaSyA8ypa_9kRcdIEkY-60YjEssmciqv7lUzU" # TODO: Put api key in env file
    
    # Simple test
    model = PerspectiveWrapper(API_KEY)
    test_texts = ["Hello world", "You are stupid and I hate you"]
    
    predictions = model.predict(test_texts)
    print(f"Predictions: {predictions}")