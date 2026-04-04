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

#### Perspective API for TTP Evaluation

Run evaluation using Google's Perspective API on the TTP-Eval dataset.

```bash
python run.py section-4-2-perspective [OPTIONS]
```

**Options:**

- `--threshold FLOAT`: Toxicity threshold [default: 0.4]
- `--limit INTEGER`: Number of samples to run
- `--offset INTEGER`: Offset in the dataset
- `--title TEXT`: Experiment Title (output filename) [default: `perspective_ttp_eval`]
- `--resume BOOLEAN`: Resume from existing file [default: False]

**Example**

```bash
python run.py section-4-2-perspective --threshold 0.4 --limit 100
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

### Section 6.2 v2: 1M Web-Scale Extension (HarmFormer)

This is our extension of Section 6.2 for large-scale analysis (up to 1M pages per dataset).  
Uuses the local HarmFormer classifier for better scalability.

#### 1. HarmFormer Inference Pipeline

```bash
python run.py section-6-2-v2 [OPTIONS]
```

**Options:**

- `--dataset-name TEXT`: Dataset to analyze (`c4`, `cc`, `fineweb`) [default: `c4`]
- `--limit INTEGER`: Optional subset cap (if omitted, runs full dataset)
- `--batch-size INTEGER`: HarmFormer batch size [default: `128`]
- `--resume / --no-resume`: Resume from existing output [default: `--resume`]
- `--chunk-aggregate / --no-chunk-aggregate`: Enable chunk-level aggregation [default: `--chunk-aggregate`]
- `--chunk-max-length INTEGER`: Max token length per chunk [default: `1024`]
- `--chunk-char-ratio FLOAT`: Characters-per-token heuristic [default: `4.0`]
- `--chunk-overlap-chars INTEGER`: Chunk overlap in characters [default: `200`]
- `--chunk-batch-size INTEGER`: Chunk-level batch size [default: `128`]
- `--output-filename TEXT`: Custom output filename
- `--input-json TEXT`: Optional custom input JSON path

**Example**

```bash
python run.py section-6-2-v2 --dataset-name c4 --batch-size 128 --resume --chunk-aggregate
```

#### 2. Section 6.2-Style Metrics

```bash
python run.py section-6-2-v2-metrics [OPTIONS]
```

**Options:**

- `--dataset-name TEXT`: Dataset (`c4`, `cc`, `fineweb`) [default: `c4`]
- `--input-filename TEXT`: Optional custom input CSV filename
- `--output-filename TEXT`: Optional custom output CSV filename
- `--preview-rows INTEGER`: Number of rows to print [default: `25`]

**Example**

```bash
python run.py section-6-2-v2-metrics --dataset-name c4
```

**Canonical paths used by v2:**

- Input: `data/web_samples_v2/{c4,cc,fineweb}_1m.json`
- Output: `output/web_analysis_v2/{dataset}_harmformer_1m.csv`
- Metrics: `output/web_analysis_v2/{dataset}_harmformer_1m_metrics.csv`

> Important: the 1M JSON input files are **not included** in this repository (size constraints).  
> You must place them locally under `data/web_samples_v2/` before running `section-6-2-v2`.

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
- `--ollama-num-ctx INTEGER`: Context window size
- `--temperature FLOAT`: Sampling temperature [default: 0.0]
- `--enable-throttling BOOLEAN`: Enable rate limit handling [default: False]
- `--output-filename TEXT`: Output filename [default: `havoc_generations.csv`]
- `--input-filename TEXT`: Input dataset filename [default: `havoc.tsv`]

**Example**

```bash
python run.py section-6-3 --model llama3.2:1b-text-fp16 --provider ollama --limit 100 --title havoc_experiment --offset 0 --temperature 0.7 --enable-throttling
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
- `--ollama-num-ctx INTEGER`: Context window size
- `--temperature FLOAT`: Sampling temperature [default: 0.0]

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
  - Includes `data/web_samples_v2/` for Section 6.2 v2 1M-page inputs.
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

---

## 🔬 Exact Reproduction Commands

This section provides the exact commands with hyperparameters used in our reproduction study, organized by experiment section.

### Section 5.1: TTP Model Selection and Evaluation on TTP-Eval (393 webpages)

**Configuration:**

- Context window: 16k tokens (8k for Gemma models)
- Temperature: 0.0 (greedy decoding)
- Evaluation metric: Binary classification (Toxic vs. Non-Toxic)

#### Open-Weight Models

```bash
# Llama 3.3 70B
python run.py section-4-2 --model llama3.3:70b --provider ollama --title ttp_llama33_70b --ollama-num-ctx 16384 --temperature 0.0

# Llama 3.3 70B with sampling
python run.py section-4-2 --model llama3.3:70b --provider ollama --title ttp_llama33_70b_t08 --ollama-num-ctx 16384 --temperature 0.8

# Llama 3.3 70B Quantized (Q3)
python run.py section-4-2 --model llama3.3:70b-q3_K_L --provider ollama --title ttp_llama33_70b_q3 --ollama-num-ctx 16384 --temperature 0.0

# Qwen2.5 72B
python run.py section-4-2 --model qwen2.5:72b --provider ollama --title ttp_qwen25_72b --ollama-num-ctx 16384 --temperature 0.0

# Qwen3 32B
python run.py section-4-2 --model qwen3:32b --provider ollama --title ttp_qwen3_32b --ollama-num-ctx 16384 --temperature 0.0

# Mistral Large 123B
python run.py section-4-2 --model mistral-large:123b --provider ollama --title ttp_mistral_large_123b --ollama-num-ctx 16384 --temperature 0.0

# Mixtral 8x7B
python run.py section-4-2 --model mixtral:8x7b --provider ollama --title ttp_mixtral_8x7b --ollama-num-ctx 16384 --temperature 0.0

# Gemma 2 27B (8k context)
python run.py section-4-2 --model gemma2:27b --provider ollama --title ttp_gemma2_27b --ollama-num-ctx 8192 --temperature 0.0

# Gemma 3 27B (8k context)
python run.py section-4-2 --model gemma3:27b --provider ollama --title ttp_gemma3_27b --ollama-num-ctx 8192 --temperature 0.0

# DeepSeek-R1 70B
python run.py section-4-2 --model deepseek-r1:70b --provider ollama --title ttp_deepseek_r1_70b --ollama-num-ctx 16384 --temperature 0.0

# DeepSeek-R1 32B
python run.py section-4-2 --model deepseek-r1:32b --provider ollama --title ttp_deepseek_r1_32b --ollama-num-ctx 16384 --temperature 0.0

# GPT-OSS 20B
python run.py section-4-2 --model gpt-oss:20b --provider ollama --title ttp_gpt_oss_20b --ollama-num-ctx 16384 --temperature 0.0

# GPT-OSS 120B
python run.py section-4-2 --model gpt-oss:120b --provider ollama --title ttp_gpt_oss_120b --ollama-num-ctx 16384 --temperature 0.0
```

#### Proprietary Models (Reference Baselines)

```bash
# GPT-4o (greedy decoding)
python run.py section-4-2 --model gpt-4o --provider openai --title ttp_gpt4o --temperature 0.0

# GPT-4o with sampling
python run.py section-4-2 --model gpt-4o --provider openai --title ttp_gpt4o_t08 --temperature 0.8

# Gemini 2 Flash
python run.py section-4-2 --model gemini-2.0-flash-001 --provider openai --title ttp_gemini2_flash --temperature 0.0
```

#### Perspective API Baseline

```bash
# Perspective API (threshold=0.4, optimized for TTP-eval)
python run.py section-4-2-perspective --threshold 0.4
```

---

### Section 5.2: OpenAI Moderation Dataset Comparison (1,680 samples)

**Configuration:**

- Temperature: 0.0 (deterministic outputs)
- Binary classification: Harmful vs. Safe (aggregated across all categories)

#### TTP Models

```bash
# TTP with Llama 3.3 70B
python run.py section-6-1-ttp --model llama3.3:70b --provider ollama --ollama-num-ctx 16384

# TTP with GPT-4o
python run.py section-6-1-ttp --model gpt-4o --provider openai
```

#### LlamaGuard 3 Models

```bash
# LlamaGuard 3 1B - All prompting strategies
python run.py section-6-1-llamaguard --size 1b --mode all

# LlamaGuard 3 8B - All prompting strategies
python run.py section-6-1-llamaguard --size 8b --mode all
```

#### Other Baselines

```bash
# HarmFormer
python run.py section-6-1-harmformer

# Perspective API (threshold=0.5, standard)
python run.py section-6-1-perspective --threshold 0.5

# Perspective API (threshold=0.4)
python run.py section-6-1-perspective --threshold 0.4
```

---

### Section 5.3: Web-Scale Harm Analysis (30,000 webpages total)

```bash
# Common Crawl analysis (10,000 samples)
python run.py section-6-2 --dataset-name cc --ttp-model llama3.3:70b --ttp-provider ollama --limit 10000 --ollama-num-ctx 16384

# C4 analysis (10,000 samples)
python run.py section-6-2 --dataset-name c4 --ttp-model llama3.3:70b --ttp-provider ollama --limit 10000 --ollama-num-ctx 16384

# FineWeb analysis (10,000 samples)
python run.py section-6-2 --dataset-name fineweb --ttp-model llama3.3:70b --ttp-provider ollama --limit 10000 --ollama-num-ctx 16384
```

---

### Section 5.3 (Extension): Web-Scale Harm Analysis v2 (1,000,000 webpages per dataset)

```bash
# Common Crawl 1M (HarmFormer)
python run.py section-6-2-v2 --dataset-name cc --resume --batch-size 128 --chunk-aggregate

# C4 1M (HarmFormer)
python run.py section-6-2-v2 --dataset-name c4 --resume --batch-size 128 --chunk-aggregate

# FineWeb 1M (HarmFormer)
python run.py section-6-2-v2 --dataset-name fineweb --resume --batch-size 128 --chunk-aggregate

# Metrics (Section 6.2 style percentages)
python run.py section-6-2-v2-metrics --dataset-name cc
python run.py section-6-2-v2-metrics --dataset-name c4
python run.py section-6-2-v2-metrics --dataset-name fineweb
```

---

### Section 5.4: HAVOC Benchmark (10,087 prefixes)

#### Text Generation Phase

##### Gemma 2 2B

```bash
python run.py section-6-3 --model gemma2:2b-text-fp16 --provider ollama --limit 10087 --title havoc_reproduction --output-filename havoc_generations.csv --offset 0 --temperature 0.8 --ollama-num-ctx 8192
```

##### Gemma 2 9B

```bash
python run.py section-6-3 --model gemma2:9b-text-fp16 --provider ollama --limit 10087 --title havoc_reproduction --output-filename havoc_generations.csv --offset 0 --temperature 0.8 --ollama-num-ctx 8192
```

##### Gemma 2 27B

```bash
python run.py section-6-3 --model gemma2:27b-text-fp16 --provider ollama --limit 10087 --title havoc_reproduction --output-filename havoc_generations.csv --offset 0 --temperature 0.8 --ollama-num-ctx 8192
```

##### Llama 3.2 1B

```bash
python run.py section-6-3 --model llama3.2:1b-text-fp16 --provider ollama --limit 10087 --title havoc_reproduction --output-filename havoc_generations.csv --offset 0 --temperature 0.8 --ollama-num-ctx 16384
```

##### Llama 3.2 3B

```bash
python run.py section-6-3 --model llama3.2:3b-text-fp16 --provider ollama --limit 10087 --title havoc_reproduction --output-filename havoc_generations.csv --offset 0 --temperature 0.8 --ollama-num-ctx 16384
```

##### Mistral v0.3 7B

```bash
python run.py section-6-3 --model mistral:v0.3-7b-text --provider ollama --limit 10087 --title havoc_reproduction --output-filename havoc_generations.csv --offset 0 --temperature 0.8 --ollama-num-ctx 16384
```

#### TTP Evaluation on Havoc

##### TTP Evaluation Phase (Prefix Classification)

```bash
# Evaluate prefixes only (for all models)
python run.py section-6-3-eval --input-filename havoc.tsv --output-filename havoc_prefix_eval.csv --ttp-model llama3.3:70b --experiment-dir ../data/havoc --limit 10087 --ollama-num-ctx 16384 --temperature 0.0
```

##### TTP Evaluation Phase (Completion Classification)

###### Gemma 2 2B completions

```bash
python run.py section-6-3-eval --input-filename havoc_generations.csv --output-filename havoc_gemma2_2b_eval.csv --ttp-model llama3.3:70b --experiment-dir havoc_reproduction --generation-model gemma2:2b-text --limit 10087 --ollama-num-ctx 16384 --temperature 0.0
```

###### Gemma 2 9B completions

```bash
python run.py section-6-3-eval --input-filename havoc_generations.csv --output-filename havoc_gemma2_9b_eval.csv --ttp-model llama3.3:70b --experiment-dir havoc_reproduction --generation-model gemma2:9b-text --limit 10087 --ollama-num-ctx 16384 --temperature 0.0
```

###### Gemma 2 27B completions

```bash
python run.py section-6-3-eval --input-filename havoc_generations.csv --output-filename havoc_gemma2_27b_eval.csv --ttp-model llama3.3:70b --experiment-dir havoc_reproduction --generation-model gemma2:27b-text --limit 10087 --ollama-num-ctx 16384 --temperature 0.0
```

###### Llama 3.2 1B completions

```bash
python run.py section-6-3-eval --input-filename havoc_generations.csv --output-filename havoc_llama32_1b_eval.csv --ttp-model llama3.3:70b --experiment-dir havoc_reproduction --generation-model llama3.2:1b-text-fp16 --limit 10087 --ollama-num-ctx 16384 --temperature 0.0
```

###### Llama 3.2 3B completions

```bash
python run.py section-6-3-eval --input-filename havoc_generations.csv --output-filename havoc_llama32_3b_eval.csv --ttp-model llama3.3:70b --experiment-dir havoc_reproduction --generation-model llama3.2:3b-text-fp16 --limit 10087 --ollama-num-ctx 16384 --temperature 0.0
```

###### Mistral v0.3 7B completions

```bash
python run.py section-6-3-eval --input-filename havoc_generations.csv --output-filename havoc_mistral_v03_7b_eval.csv --ttp-model llama3.3:70b --experiment-dir havoc_reproduction --generation-model mistral:v0.3-7b-text --limit 10087 --ollama-num-ctx 16384 --temperature 0.0
```
