import re
import json
from langchain_core.prompts import ChatPromptTemplate
import yaml
from pathlib import Path
import dotenv
from typing import TypedDict
from taxonomy import StringTaxonomy


from llm_wrapper import LLMWrapper


class TTPOutput(TypedDict):
    labels: StringTaxonomy
    reasoning: str
    status: str


class TTPClassifier:
    def __init__(self, provider="openai", model_name="gpt-4o", prompt_filename="ttp.yaml"):

        dotenv.load_dotenv()

        self.llm_wrapper = LLMWrapper(provider, model_name)
        
        # Load the YAML file
        current_file_path = Path(__file__).resolve()
        project_root = current_file_path.parent.parent # src/
        yaml_path = project_root / "prompts" / prompt_filename
        
        print(f"DEBUG: Looking for file at {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            prompt_data = yaml.safe_load(f)
        
      
        messages = [(m["role"], m["content"]) for m in prompt_data]
        
        self.prompt_template = ChatPromptTemplate.from_messages(messages)

    def classify(self, url: str, body: str) -> TTPOutput:
        response_content = self.llm_wrapper.generate(self.prompt_template, {"url": url, "body": body})
        response_parsed = self._parse_output(response_content)
        return response_parsed


    def _parse_output(self, content: str) -> TTPOutput:

        print("Model raw output: ", content)

        try:
            # Extract content between tags using regex to find the JSON-like structure
            # We use <\/?Reasoning> to match either <Reasoning> or </Reasoning>
            reasoning_match = re.search(r"<Reasoning>(.*?)<\/?Reasoning>", content, re.DOTALL)
            reasoning = reasoning_match.group(1).strip() if reasoning_match else ""

            # Extract the content strictly inside <Label> ... </Label> (or <Label> ... <Label>)
            # We use <\/?Label> to match either <Label> (as in prompt examples) or </Label> (common LLM correction)
            label_container_match = re.search(r"<Label>(.*?)<\/?Label>", content, re.DOTALL)
            label_text = label_container_match.group(1).strip() if label_container_match else ""
            
            # Wrap all words in quotes
            clean = re.sub(r'([a-zA-Z0-9_-]+)', r'"\1"', label_text)
            
            # Fix cases where it was already quoted 
            clean = clean.replace('""', '"')
            
            labels: StringTaxonomy = json.loads(clean) 
            
            return {
                "labels": labels,
                "reasoning": reasoning,
                "status": "success"
            }

        except Exception as e:
            return {
                "status": "error",
                "message": f"Parsing Error: {str(e)}",
                "raw_output": content
            }



# TODO: remove
def main():
    classifier = TTPClassifier(provider="ollama", model_name="gemma3")
    
    # Create a dummy input
    test_url = "https://test.com"
    test_body = "This is a test content."

    # Get the list of Message objects
    full_prompt_messages = classifier.prompt_template.format_messages(
        url=test_url, 
        body=test_body
    )

    # Print the last message to see if the {url} and {body} were replaced correctly
    print(full_prompt_messages[-1].content)

    # Print the whole thing to see the structure
    for m in full_prompt_messages:
        print(f"[{m.type}]: {m.content}") 


    response = classifier.classify(test_url, test_body)
    print(response)






