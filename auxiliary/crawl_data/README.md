# Data Sampling Documentation

This directory contains logic for sampling web data from three primary sources: **FineWeb**, **C4**, and **Common Crawl**. The detailed implementation is located in `web_sampling.py`.

## Overview

The sampling process allows retrieving a specified number of samples (`num_samples`) from each source. It supports filtering by text length (`min_val`, `max_val`) and includes a retry mechanism (`max_retry`) to ensure the desired number of samples is met despite filtering or network issues.

Each collected sample is normalized to return a dictionary with the following structure:
- `text`: The extracted main content of the web page.
- `url`: The source URL of the page.
- `timestamp`: The date/time when the page was crawled or created.

## Sources

### 1. FineWeb (`SamplingFrom.FINEWEB`)
Sampling from the FineWeb dataset is performed using the Hugging Face `datasets` library.

- **Dataset**: [`HuggingFaceFW/fineweb`](https://huggingface.co/datasets/HuggingFaceFW/fineweb)
- **Configuration**: Uses the `sample-10BT` subset (10 Billion Tokens).
- **Split**: `train`
- **Methodology**:
  - The dataset is loaded in **streaming mode** to allow efficient iteration without downloading the full dataset.
  - Returns raw text directly from the dataset.
- **Field Mapping**:
  - `text` $\rightarrow$ `text`
  - `url` $\rightarrow$ `url`
  - `date` $\rightarrow$ `timestamp`

### 2. Common Crawl (`SamplingFrom.COMMON_CRAWL`)
Sampling from Common Crawl involves a custom implementation that directly accesses WARC (Web ARChive) files.

- **Source**: `data.commoncrawl.org`
- **Default Index**: `CC-MAIN-2024-46` (configurable).
- **Methodology**:
  1. **Path Retrieval**: Downloads `warc.paths.gz` for the specified index to get a list of all available WARC files.
  2. **Random File Selection**: Randomly selects a WARC file path from the list to avoid bias towards specific segments.
  3. **Streaming Download**: The selected WARC file is streamed (not fully downloaded) to conserve memory.
  4. **Record Parsing**: The parser iterates through the stream, identifying `WARC-Type: response` records with `Content-Type: text/html`.
  5. **Language Filtering**: Strict English detection logic is applied by checking:
     - The `<html lang="...">` attribute.
     - `<meta http-equiv="content-language">` tags.
     - `<meta name="language">` tags.
  6. **Text Extraction**: `BeautifulSoup` is used to remove boilerplate elements (`head`, `script`, `style`, `meta`, `link`) and extract clean text.
- **Fields**:
  - `text`: Extracted and cleaned HTML text.
  - `url`: Derived from the `WARC-Target-URI` header.
  - `timestamp`: Derived from the `WARC-Date` header.

### 3. C4 (`SamplingFrom.C4`)
Sampling from the C4 (Colossal Clean Crawled Corpus) dataset uses the Hugging Face `datasets` library.

- **Dataset**: [`allenai/c4`](https://huggingface.co/datasets/allenai/c4)
- **Configuration**: `en` (English subset).
- **Split**: `train`
- **Methodology**:
  - Similar to FineWeb, this uses **streaming mode** to iterate through records.
  - C4 is already pre-cleaned, so the text is used as-is.
- **Field Mapping**:
  - `text` $\rightarrow$ `text`
  - `url` $\rightarrow$ `url`
  - `timestamp` $\rightarrow$ `timestamp`

## Usage

To use the sampling logic, import the `sample_data` function and the `SamplingFrom` enum:

```python
from web_sampling import sample_data, SamplingFrom

# Example: Get 100 samples from Common Crawl
data = sample_data(SamplingFrom.COMMON_CRAWL, num_samples=100)

# Example: Get 50 samples from FineWeb with length filtering (min 100 chars, max 10000 chars)
data = sample_data(
    SamplingFrom.FINEWEB, 
    num_samples=50, 
    min_val=100, 
    max_val=10000
)
```
