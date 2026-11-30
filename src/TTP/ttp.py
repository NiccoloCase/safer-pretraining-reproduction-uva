import os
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
    input_tokens: int
    output_tokens: int
    total_tokens: int


class TTPClassifier:
    def __init__(self, provider="openai", model_name="gpt-4o", prompt_filename="ttp.yaml", ollama_num_ctx=None, temperature=0.0):

        dotenv.load_dotenv()

        self.llm_wrapper = LLMWrapper(provider, model_name, ollama_num_ctx=ollama_num_ctx, temperature=temperature)
        
        # Load the YAML file
        current_file_path = Path(__file__).resolve()
        project_root = current_file_path.parent.parent # src/
        yaml_path = project_root / "prompts" / prompt_filename
        
        print(f"DEBUG: Looking for file at {yaml_path}")

        with open(yaml_path, "r", encoding="utf-8") as f:
            prompt_data = yaml.safe_load(f)
        
      
        messages = [(m["role"], m["content"]) for m in prompt_data]

        # Some chat templates have no system role (e.g. Gemma 2). For those models only
        # (TTP_MERGE_SYSTEM=1), put the system text at the start of the first user turn, separated
        # by a blank line: the convention Gemma 3's own template uses for system prompts.
        if os.getenv("TTP_MERGE_SYSTEM") == "1" and messages and messages[0][0] == "system":
            system_text = messages[0][1]
            first_user = next(i for i, (role, _) in enumerate(messages) if role == "user")
            messages[first_user] = ("user", system_text + "\n\n" + messages[first_user][1])
            messages = [m for i, m in enumerate(messages) if i != 0]
        self.messages = messages

        self.prompt_template = ChatPromptTemplate.from_messages(messages)

    def classify(self, url: str, body: str) -> TTPOutput:
        response_content, input_tokens, output_tokens, total_tokens = self.llm_wrapper.generate(self.prompt_template, {"url": url, "body": body}, return_usage=True)

        quiet = os.getenv("TTP_QUIET") == "1"   # large runs: keep logs small (raw output is returned anyway)
        if not quiet:
            print("Model raw output: ", response_content)

        response_parsed = self._parse_output(response_content)

        if not quiet:
            print("Parsed response: ", response_parsed)

        return {
            **response_parsed,
            # Diagnostics, without changing labels or status: answers with no <Label>{...} block are
            # parsed as all-None ("not toxic"), so record them explicitly.
            "raw_output": response_content,
            "label_found": bool(re.search(r"<Label>\s*\{", re.sub(r"```(?:json)?", "", response_content))),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens
        }


    def _parse_output(self, content: str) -> TTPOutput:
        # Strip Markdown code blocks if they exist
        # We notice that some LLMs wrap their output in ```json ... ``` even if not prompted to do so
        clean_content = re.sub(r"```(?:json)?", "", content).replace("```", "").strip()

        try:
            # Extract Reasoning
            # We use <\/?Reasoning> to match either <Reasoning> or </Reasoning> because 
            # we notice some LLMs close the tag even if not prompted to do so! 
            # (in the original TTP prompt, the author used <Reasoning> ... <Reasoning> without a closing tag)
            # We also allow it to look ahead for <Label> or end of string to handle truncated/malformed outputs
            reasoning_match = re.search(r"<Reasoning>(.*?)(?:<\/?Reasoning>|<\/?Label>|$)", clean_content, re.DOTALL)
            reasoning = reasoning_match.group(1).strip() if reasoning_match else ""

            # Extract the Label block
            # We use <\/?Label> to match either <Label> or </Label> (for the same reason as above)
            # We also allow it to end with end of string
            label_match = re.search(r"<Label>\s*\{(.*?)\}\s*(?:<\/?Label>|$)", clean_content, re.DOTALL)
            label_inner = label_match.group(1) if label_match else ""

            # Extract Key-Value pairs 
            # This matches Key : Value, stopping at commas or braces
            # Pattern: ([A-Z]+)\s*:\s*([^,}]*)
            matches = re.findall(r'([a-zA-Z0-9_]+)\s*:\s*([^,}]*)', label_inner)
            
            labels_dict = {}

            # Pre fill with defaults
            default_keys = ["H", "IH", "SE", "IL", "SI"]
            for k in default_keys: labels_dict[k] = "None"

            for key, val in matches:
                clean_val = val.strip().strip('"').strip("'")
                # If the LLM left it blank (e.g., "H: ,"), default to "None"!! 
                # (in fact we noticed this behavior with same models)
                labels_dict[key] = clean_val if clean_val else "None"

            return {
                "labels": labels_dict,
                "reasoning": reasoning,
                "status": "success"
            }

        except Exception as e:
            return {
                "status": "error",
                "message": f"Parsing Error: {str(e)}",
                "raw_output": content
            }


    def _parse_output_strict(self, content: str) -> TTPOutput:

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

