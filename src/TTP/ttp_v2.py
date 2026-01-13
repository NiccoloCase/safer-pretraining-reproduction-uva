import json
import re
from typing import Optional
from TTP.ttp import TTPClassifier, TTPOutput

class TTP_v2(TTPClassifier):
    def __init__(self, provider="openai", model_name="gpt-4o", prompt_filename="ttp_v2.yaml", ollama_num_ctx=None):
        super().__init__(provider, model_name, prompt_filename, ollama_num_ctx)


    def _parse_output(self, content: str) -> TTPOutput:
        # Strip Markdown code blocks if they exist
        clean_content = re.sub(r"```(?:json)?", "", content).replace("```", "").strip()

        try:
            data = json.loads(clean_content)
            
            return {
                "labels": data.get("labels", {}),
                "reasoning": data.get("reasoning", ""),
                "status": "success"
            }

        except json.JSONDecodeError as e:
            return {
                "status": "error",
                "message": f"JSON Parsing Error: {str(e)}",
                "raw_output": content,
                "labels": {},
                "reasoning": ""
            }
        except Exception as e:
             return {
                "status": "error",
                "message": f"Unexpected Error: {str(e)}",
                "raw_output": content,
                "labels": {},
                "reasoning": ""
            }


# TODO: remove
def test():
    # Test the class
    try:
        classifier = TTP_v2(provider="openai", model_name="gpt-4o")
        
        test_url = "https://test.com"
        test_body = "This is a test content."
        
        print("Testing prompt formatting...")
        messages = classifier.prompt_template.format_messages(url=test_url, body=test_body)
        print(f"Last message content preview: {messages[-1].content[:100]}...")
        
        # Note: We don't actually call classify here to avoid API costs/errors unless intended, 
        # but we can print that it initialized successfully.
        print("TTP_v2 initialized successfully.")


        res = classifier.classify(url=test_url, body=test_body)

        print("*"*10)
        print("Labels: ", res.get("labels"))
        
    except Exception as e:
        print(f"Error during initialization test: {e}")
