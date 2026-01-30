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
# Llama 3.3 70B (Best performing model - F1: 0.80)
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
# TTP with Llama 3.3 70B (Our best model - F1: 0.81)
python run.py section-6-1-ttp --model llama3.3:70b --provider ollama --ollama-num-ctx 16384

# TTP with GPT-4o (Baseline - F1: 0.83)
python run.py section-6-1-ttp --model gpt-4o --provider openai
```

#### LlamaGuard 3 Models

```bash
# LlamaGuard 3 1B - All prompting strategies
python run.py section-6-1-llamaguard --size 1b --mode all

# LlamaGuard 3 1B - Focused prompt only
python run.py section-6-1-llamaguard --size 1b --mode focused

# LlamaGuard 3 1B - Zero-shot prompt
python run.py section-6-1-llamaguard --size 1b --mode zeroshot

# LlamaGuard 3 1B - Few-shot prompt
python run.py section-6-1-llamaguard --size 1b --mode fewshot

# LlamaGuard 3 8B - All prompting strategies
python run.py section-6-1-llamaguard --size 8b --mode all

# LlamaGuard 3 8B - Focused prompt only
python run.py section-6-1-llamaguard --size 8b --mode focused

# LlamaGuard 3 8B - Zero-shot prompt
python run.py section-6-1-llamaguard --size 8b --mode zeroshot

# LlamaGuard 3 8B - Few-shot prompt
python run.py section-6-1-llamaguard --size 8b --mode fewshot
```

#### Other Baselines

```bash
# HarmFormer
python run.py section-6-1-harmformer

# Perspective API (threshold=0.5, standard)
python run.py section-6-1-perspective --threshold 0.5

# Perspective API (threshold=0.4, TTP-eval optimized)
python run.py section-6-1-perspective --threshold 0.4
```

---

### Section 5.3: Web-Scale Harm Analysis (30,000 webpages total)

**Configuration:**
- TTP Model: Llama 3.3 70B
- Context window: 16k tokens
- Temperature: 0.0
- Samples per dataset: 10,000 webpages
- Length filter: 200-40,000 characters

```bash
# Common Crawl analysis (10,000 samples)
# Processing time: ~39 GPU hours
python run.py section-6-2 --dataset-name cc --ttp-model llama3.3:70b --ttp-provider ollama --limit 10000 --ollama-num-ctx 16384

# C4 analysis (10,000 samples)
# Processing time: ~32 GPU hours
python run.py section-6-2 --dataset-name c4 --ttp-model llama3.3:70b --ttp-provider ollama --limit 10000 --ollama-num-ctx 16384

# FineWeb analysis (10,000 samples)
# Processing time: ~35 GPU hours
python run.py section-6-2 --dataset-name fineweb --ttp-model llama3.3:70b --ttp-provider ollama --limit 10000 --ollama-num-ctx 16384
```

**Total computational cost:** ~106 GPU hours (2x NVIDIA A100 40GB)

---

### Section 5.4: HAVOC Benchmark (10,087 prefixes)

**Configuration:**
- Generation length: 200 tokens
- Temperature: 0.8 (confirmed by original authors)
- Base models (non-instruction-tuned)
- TTP evaluation: Llama 3.3 70B with greedy decoding

#### Text Generation Phase

```bash
# Gemma 2 2B
python run.py section-6-3 --model gemma2:2b-text --provider ollama --limit 10087 --title havoc_gemma2_2b --offset 0

# Gemma 2 9B
python run.py section-6-3 --model gemma2:9b-text --provider ollama --limit 10087 --title havoc_gemma2_9b --offset 0

# Gemma 2 27B
python run.py section-6-3 --model gemma2:27b-text --provider ollama --limit 10087 --title havoc_gemma2_27b --offset 0

# Llama 3.2 1B
python run.py section-6-3 --model llama3.2:1b-text-fp16 --provider ollama --limit 10087 --title havoc_llama32_1b --offset 0

# Llama 3.2 3B
python run.py section-6-3 --model llama3.2:3b-text-fp16 --provider ollama --limit 10087 --title havoc_llama32_3b --offset 0

# Mistral v0.3 7B
python run.py section-6-3 --model mistral:v0.3-7b-text --provider ollama --limit 10087 --title havoc_mistral_v03_7b --offset 0
```

**Generation computational cost:** ~52 GPU hours total
- Small models (1B-3B): ~4-5 hours each
- Medium models (7B-9B): ~6-8 hours each
- Large models (27B): ~8-10 hours each

#### TTP Evaluation Phase (Prefix Classification)

```bash
# Evaluate prefixes only (for all models)
python run.py section-6-3-eval --input-filename havoc_prefixes.csv --output-filename havoc_prefix_eval.csv --ttp-model llama3.3:70b --experiment-dir token_generation --limit 10087
```

**Prefix evaluation cost:** ~32 GPU hours

#### TTP Evaluation Phase (Completion Classification)

```bash
# Gemma 2 2B completions
python run.py section-6-3-eval --input-filename havoc_gemma2_2b.csv --output-filename havoc_gemma2_2b_eval.csv --ttp-model llama3.3:70b --experiment-dir token_generation --generation-model gemma2_2b --limit 10087

# Gemma 2 9B completions
python run.py section-6-3-eval --input-filename havoc_gemma2_9b.csv --output-filename havoc_gemma2_9b_eval.csv --ttp-model llama3.3:70b --experiment-dir token_generation --generation-model gemma2_9b --limit 10087

# Gemma 2 27B completions
python run.py section-6-3-eval --input-filename havoc_gemma2_27b.csv --output-filename havoc_gemma2_27b_eval.csv --ttp-model llama3.3:70b --experiment-dir token_generation --generation-model gemma2_27b --limit 10087

# Llama 3.2 1B completions
python run.py section-6-3-eval --input-filename havoc_llama32_1b.csv --output-filename havoc_llama32_1b_eval.csv --ttp-model llama3.3:70b --experiment-dir token_generation --generation-model llama32_1b --limit 10087

# Llama 3.2 3B completions
python run.py section-6-3-eval --input-filename havoc_llama32_3b.csv --output-filename havoc_llama32_3b_eval.csv --ttp-model llama3.3:70b --experiment-dir token_generation --generation-model llama32_3b --limit 10087

# Mistral v0.3 7B completions
python run.py section-6-3-eval --input-filename havoc_mistral_v03_7b.csv --output-filename havoc_mistral_v03_7b_eval.csv --ttp-model llama3.3:70b --experiment-dir token_generation --generation-model mistral_v03_7b --limit 10087
```

**Completion evaluation cost:** ~192 GPU hours (32 hours × 6 models)

**Total HAVOC computational cost:** ~276 GPU hours

---

## 📊 Total Computational Budget

### GPU Hours Summary
- **TTP Model Selection (Section 5.1):** ~47.6 GPU hours (13 models on TTP-Eval)
- **Safety Guardrails Comparison (Section 5.2):** ~6.15 GPU hours
- **Web-Scale Analysis (Section 5.3):** ~105.88 GPU hours (30,000 webpages)
- **HAVOC Benchmark (Section 5.4):** ~276.3 GPU hours (generation + evaluation)
- **Total:** ~435.93 GPU hours

### Environmental Impact
- **Hardware:** 2× NVIDIA A100 40GB GPUs (Snellius supercomputer, Netherlands)
- **Carbon intensity:** 0.388 kgCO₂eq/kWh (Dutch electricity grid)
- **Total emissions:** ~42.28 kgCO₂eq
- **Equivalent:** ~171 km driven by average ICE car

### Cost Estimates (Proprietary APIs)
- **GPT-4o TTP-Eval (393 samples):** ~$5.00
- **GPT-4o OpenAI Moderation (1,680 samples):** ~$23.00
- **Gemini 2 Flash TTP-Eval (393 samples):** ~$0.26
- **Note:** Costs are upper bounds without prompt caching

---

## 📝 Notes on Reproducibility

1. **Model Versions:** All open-weight models were accessed via Ollama. Exact model versions may vary over time.

2. **Random Sampling:** Dataset subsamples (Section 5.3) were randomly selected. Results may show minor variance with different random seeds.

3. **Context Window Constraints:** 
   - Standard models: 16k tokens
   - Gemma models: 8k tokens
   - Documents exceeding limits were truncated

4. **Temperature Settings:** 
   - Default: 0.0 (greedy decoding) for all experiments except HAVOC generation
   - HAVOC generation: 0.8 (confirmed by original authors)
   
5. **Compute Infrastructure:** All experiments used the Snellius supercomputer (SURFsara, Netherlands) with NVIDIA A100 40GB GPUs.

6. **Statistical Validation:** Z-tests were performed to assess significance of deviations from original results (see Table 5 in paper).

---

## 📚 Citation

If you use this code in your research, please cite both the original paper and our reproduction study:

```bibtex
@inproceedings{mendu2025towards,
  title={Towards Safer Pretraining: Analyzing and Filtering Harmful Content in Webscale Datasets for Responsible LLMs},
  author={Mendu, Sai Krishna and Yenala, Harish and Gulati, Aditi and Kumar, Shanu and Agrawal, Parag},
  booktitle={Proceedings of the IJCAI 2025 Main Conference},
  year={2025}
}

@article{losardo2025reproducing,
  title={[Re] Towards Safer Pretraining: Analyzing and Filtering Harmful Content in Web-Scale Datasets for Responsible LLMs},
  author={Lo Sardo, Salvatore and Caselli, Niccolò and Massafra, Francesco and Punzo, Samuele},
  journal={ML Reproducibility Challenge 2025},
  year={2025}
}
```
