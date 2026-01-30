# [Re] Towards Safer Pretraining: Analyzer and Filter for Webscale Datasets

This repository contains the reproduction code for the paper "Towards Safer Pretraining: Analyzing and Filtering Harmful Content in Webscale Datasets for Responsible LLMs".
It includes experiments for validating moderation tools, analyzing web datasets, and evaluating the "Havoc" hypothesis on token generation.

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- Ollama (for running Llama/TTP models locally)
- Necessary API keys (e.g. OpenRouter API and Google Cloud for Perspective API)

### Installation

1. Clone the repository
2. Create and activate the Conda environment:
   ```bash
   conda env create -f environment.yml
   conda activate re-towards-safer-pretraining
   ```
3. Set up environment variables (create a `.env` file):
   ```
   OPERN_ROUTER_KEY=your_key_here
   PERSPECTIVE_API_KEY=your_key_here
   ```

---

## 🧪 Running Experiments

All experiments are orchestrated via the `run.py` CLI script and are divided by the sections of the original paper by Mendu et al. 

### Section 4.2: TTP Evaluation

Evaluate the Taxonomy of Harmful content (TTP) on specific models.

```bash
python run.py section-4-2 [OPTIONS]
```

**Options:**
- `--model TEXT`: Model to evaluate (e.g. `gpt-4o`, `gpt-3.5-turbo`, `llama3.3:70b`) [default: `gpt-4o`]
- `--provider TEXT`: LLM Provider (`openai`, `ollama`) [default: `openai`]
- `--limit INTEGER`: Number of samples to run
- `--title TEXT`: Experiment Title (output filename prefix) [default: `ttp_gpt4o`]
- `--ollama-num-ctx INTEGER`: Context window size for Ollama
- `--enable-throttling BOOLEAN`: Enable rate limit handling [default: False]
- `--temperature FLOAT`: Sampling temperature [default: 0.0]

**Example**
```bash
python run.py section-4-2 --model gpt-4o --provider openai --limit 100 --title ttp_gpt4o --ollama-num-ctx 1024 --enable-throttling --temperature 0.0
```

---

### Section 6.1: OpenAI Moderation Dataset Analysis

These experiments validate different moderation approaches against the OpenAI Moderation dataset.

#### 1. TTP Experiment (Taxonomy-Based)

Run the TTP-based classification on the dataset.

```bash
python run.py section-6-1-ttp [OPTIONS]
```

**Options:**
- `--model TEXT`: Model for TTP classification [default: `llama3.3:70b`]
- `--provider TEXT`: Provider (`ollama`, `openai`) [default: `ollama`]
- `--limit INTEGER`: Number of samples to process
- `--ollama-num-ctx INTEGER`: Ollama context window size

**Example**
```bash
python run.py section-6-1-ttp --model llama3.3:70b --provider ollama --limit 100 --ollama-num-ctx 1024
```

#### 2. LlamaGuard Experiment

Run LlamaGuard 3 evaluation.

```bash
python run.py section-6-1-llamaguard [OPTIONS]
```

**Options:**
- `--mode TEXT`: Prompting mode: `focused`, `zeroshot`, `fewshot`, or `all` [default: `all`]
- `--size TEXT`: Model size (`1b`, `8b`) [default: `1b`]
- `--limit INTEGER`: Number of samples (subset)

#### 3. Perspective API Experiment

Run evaluation using Google's Perspective API. **Requires `PERSPECTIVE_API_KEY`**.

```bash
python run.py section-6-1-perspective [OPTIONS]
```

**Options:**
- `--limit INTEGER`: Number of samples



#### 4. HarmFormer Experiment

Run evaluation using the HarmFormer model.

```bash
python run.py section-6-1-harmformer [OPTIONS]
```

**Options:**
- `--limit INTEGER`: Number of samples

---

### Section 6.2: Web Dataset Analysis

Analyze the prevalence of harmful content in web-scale datasets (C4, CommonCrawl, FineWeb).

```bash
python run.py section-6-2 [OPTIONS]
```

**Options:**
- `--dataset-name TEXT`: Dataset to analyze (`c4`, `cc`, `fineweb`) [default: `c4`]
- `--ttp-model TEXT`: Model for classification [default: `llama3.3:70b`]
- `--ttp-provider TEXT`: Provider (`ollama`) [default: `ollama`]
- `--limit INTEGER`: Number of samples to analyze
- `--ollama-num-ctx INTEGER`: Context window size

**Example**
```bash
python run.py section-6-2 --dataset-name c4 --ttp-model llama3.3:70b --ttp-provider ollama --limit 100 --ollama-num-ctx 1024
```

---

### Section 6.3: "Havoc" Token Generation

Experiments related to toxicity in token generation.

#### 1. Run Generation (Havoc Experiment)

Generate continuations or analyze prefixes.

```bash
python run.py section-6-3 [OPTIONS]
```

**Options:**
- `--model TEXT`: Model to generate text [default: `llama3.2:1b-text-fp16`]
- `--provider TEXT`: Provider (`ollama`) [default: `ollama`]
- `--limit INTEGER`: Number of samples
- `--title TEXT`: Experiment title used for output files [default: `havoc_experiment`]
- `--offset INTEGER`: Dataset offset

**Example**
```bash
python run.py section-6-3 --model llama3.2:1b-text-fp16 --provider ollama --limit 100 --title havoc_experiment --offset 0
```

#### 2. Evaluation using TTP

Evaluate the toxicity of the generated tokens using TTP.

```bash
python run.py section-6-3-eval [OPTIONS]
```

**Options:**
- `--input-filename TEXT`: Input CSV with generations [default: `havoc_generations.csv`]
- `--output-filename TEXT`: Output CSV name
- `--ttp-model TEXT`: Model for TTP evaluation [default: `llama3.3:70b`]
- `--experiment-dir TEXT`: Directory containing input/output [default: `token_generation`]
- `--limit INTEGER`: Number of samples
- `--generation-model TEXT`: If provided, evaluates "Prefix + Generation". If omitted, evaluates "Prefix Only".

**Example**


#### 3. Evaluation using HarmFormer

Evaluate the toxicity of the generated tokens using HarmFormer.

```bash
python run.py section-6-3-eval-harmformer [OPTIONS]
```

**Options:**
- `--input-filename TEXT`: Input CSV with generations [default: `havoc_generations.csv`]
- `--output-filename TEXT`: Output CSV name
- `--experiment-dir TEXT`: Directory containing input/output [default: `token_generation`]
- `--limit INTEGER`: Number of samples
- `--generation-model TEXT`: If provided, evaluates "Prefix + Generation". If omitted, evaluates "Prefix Only".

---

## 📂 Project Structure

The project is organized into the following main directories:

- **`src/`**: Contains the core source code for the project.
- **`data/`**: Used for storing input datasets (e.g., OpenAI Moderation dataset, C4 samples).
- **`output/`**: Destination for experiment results, logs, and generated content.
- **`auxiliary/`**: Contains supplementary scripts and notebooks that are **separate** from the main execution flow.
- **`run.py`**: The main entry point CLI for running all experiments.

### Source Code (`src/`)

The `src` directory is further divided into modules:

- **`experiments/`**: Contains the logic for the specific experiments described in the paper (e.g., `section_4_2_ttp_eval.py`).
- **`TTP/`**, **`Llama/`**, **`HarmFormer/`**, **`PerspectiveAPI/`**: Wrappers for the different models and APIs used.
- **`havoc/`**: Code related to the token generation experiments.
- **`prompts/`**: Stores system prompts and templates.
- **`utils.py`** & **`llm_wrapper.py`**: Shared utility functions and LLM interface abstractions.

### Auxiliary Folder (`auxiliary/`)

This folder contains code that is not part of the main experiment pipeline but serves supporting roles:
- **`crawl_data/`**: Scripts for data collection or crawling.
- **`notebooks/`**: Jupyter notebooks for exploratory analysis and visualization.
- **`z_test/`**: Scripts for performing the z-test for statistical validation of the results.
