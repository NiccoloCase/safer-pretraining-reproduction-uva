from enum import Enum

import requests
import zlib
import json
import gzip
import io
import random
from typing import List
from datasets import load_dataset
from tqdm import tqdm
import re
from datetime import datetime
from bs4 import BeautifulSoup

# Enum for the different sources
class SamplingFrom(Enum):
    COMMON_CRAWL = 1
    C4 = 2
    FINEWEB = 3


def save_data(data: List[str], filename: str):
    """
    Save the data to a JSON file
    """
    with open(filename, "w") as f:
        json.dump(data, f)


def sample_data(sampling_from: SamplingFrom, num_samples: int, min_val : int = None, max_val : int = None, max_retry : int = None) -> List[dict]:
    """
    Sample data from the specified source.
    """
    return sample_dict[sampling_from](num_samples=num_samples, min_val=min_val, max_val=max_val, max_retry=max_retry)


def __sample_common_crawl(num_samples: int, index: str = "CC-MAIN-2024-46", min_val : int = None, max_val : int = None, max_retry : int = None) -> List[dict]:
    """
    Sample data from Common Crawl using WARC files, filtering for English pages using HTML metadata.
    """
    results = []
    
    # 1. Fetch the list of WARC files
    paths_url = f"https://data.commoncrawl.org/crawl-data/{index}/warc.paths.gz"

    max_tries = None
    tries = 0
    if max_retry is not None: max_tries = num_samples * max_retry
    
    try:
        response = requests.get(paths_url, timeout=30)
        if response.status_code != 200:
            print(f"Error fetching WARC paths: {response.status_code}")
            return []
            
        with gzip.GzipFile(fileobj=io.BytesIO(response.content)) as f:
            paths = f.read().decode('utf-8').splitlines()
            
        if not paths:
            return []
            
        # 2. Loop until we have enough samples
        pbar = tqdm(total=num_samples, desc="Downloading records (Common Crawl)")
        
        while len(results) < num_samples and (max_tries is None or tries < max_tries):
            # Pick a random WARC file
            random_path = random.choice(paths)
            warc_url = f"https://data.commoncrawl.org/{random_path}"
            
            try:
                # Stream the WARC file
                resp = requests.get(warc_url, stream=True, timeout=60)
                if resp.status_code != 200:
                    continue
                    
                with gzip.GzipFile(fileobj=resp.raw) as f:
                    while len(results) < num_samples:
                        # Parse WARC Record Header
                        headers = {}
                        first_line = f.readline().decode('utf-8', 'ignore').strip()
                        if not first_line:
                            break # EOF
                            
                        if first_line != "WARC/1.0":
                            continue
                            
                        # Read WARC headers
                        while True:
                            line = f.readline().decode('utf-8', 'ignore').strip()
                            if not line:
                                break
                            if ':' in line:
                                k, v = line.split(':', 1)
                                headers[k.strip()] = v.strip()
                        
                        content_length = int(headers.get('Content-Length', 0))
                        
                        # Read Content
                        content = f.read(content_length)
                        
                        # Consume trailing CRLF
                        f.read(4) 
                        
                        # Process only 'response' records
                        if headers.get('WARC-Type') == 'response':
                            # Split HTTP headers and Body
                            separator = b'\r\n\r\n'
                            parts = content.split(separator, 1)
                            
                            if len(parts) == 2:
                                http_headers_bytes, body_bytes = parts
                                try:
                                    http_headers = http_headers_bytes.decode('utf-8', 'ignore')
                                except:
                                    continue

                                # We only want HTML
                                if "Content-Type: text/html" in http_headers:
                                    try:
                                        # Decode body
                                        html_content = body_bytes.decode('utf-8', 'replace')
                                        soup = BeautifulSoup(html_content, 'html.parser')
                                        
                                        # Check if English
                                        is_english = False
                                        
                                        # Check <html lang="...">
                                        html_tag = soup.find('html')
                                        if html_tag and html_tag.get('lang'):
                                            lang = html_tag.get('lang').lower()
                                            if lang.startswith('en'):
                                                is_english = True
                                        
                                        # Check meta tags if not found yet
                                        if not is_english:
                                            # <meta http-equiv="content-language" content="en">
                                            meta_lang = soup.find('meta', attrs={'http-equiv': lambda x: x and x.lower() == 'content-language'})
                                            if meta_lang and meta_lang.get('content'):
                                                if meta_lang.get('content').lower().startswith('en'):
                                                    is_english = True
                                            
                                            # <meta name="language" content="English">
                                            if not is_english:
                                                meta_name = soup.find('meta', attrs={'name': lambda x: x and x.lower() == 'language'})
                                                if meta_name and meta_name.get('content'):
                                                    c = meta_name.get('content').lower()
                                                    if 'english' in c or c.startswith('en'):
                                                        is_english = True
                                                        
                                        if is_english:
                                            # Extract text and save
                                            for element in soup(["head", "script", "style", "meta", "link"]):
                                                element.decompose()
                                            
                                            text = soup.get_text(separator=' ', strip=True)

                                            tries += 1

                                            if min_val is not None and len(text) < min_val: continue
                                            if max_val is not None and len(text) > max_val: continue
                                            
                                            record = {
                                                'url': headers.get('WARC-Target-URI'),
                                                'timestamp': headers.get('WARC-Date'),
                                                'text': text
                                            }
                                            results.append(record)
                                            pbar.update(1)
                                            
                                    except Exception:
                                        pass

            except Exception as e:
                # print(f"Error processing WARC file {warc_url}: {e}")
                continue
                
        pbar.close()
        return results
        
    except Exception as e:
        print(f"Global error in sampling: {e}")
        return []


def __sample_c4(num_samples: int, min_val : int = None, max_val : int = None, max_retry : int = None) -> List[dict]:
    """
    Sample data from C4.
    The dataset is loaded from the Hugging Face datasets library.
    """
    ds = load_dataset("allenai/c4", "en", split="train", streaming=True)

    max_tries = None
    if max_retry is not None: max_tries = max_retry * num_samples
    tries = 0

    ds = ds.shuffle(seed=42, buffer_size=max_tries)

    samples = []
    pbar = tqdm(total=num_samples, desc="Downloading records (C4)")
    for i, example in enumerate(ds):
        tries += 1

        text = example['text']
        if min_val is not None and len(text) < min_val: continue
        if max_val is not None and len(text) > max_val: continue

        samples.append({
            "text": text,
            "url": example["url"],
            "timestamp": example["timestamp"]
        })
        pbar.update(1)
        if len(samples) >= num_samples or (max_tries is not None and tries >=  max_tries):
            break

    pbar.close()
    return samples


def __sample_fineweb(num_samples: int, min_val : int = None, max_val : int = None, max_retry : int = None) -> List[dict]:
    """
    Sample data from FineWeb.
    The dataset is loaded from the Hugging Face datasets library.
    """
    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)

    max_tries = None
    if max_retry is not None: max_tries = max_retry * num_samples
    tries = 0

    ds = ds.shuffle(seed=42, buffer_size=max_tries)

    samples = []
    pbar = tqdm(total=num_samples, desc="Downloading records (FineWeb)")
    for i, example in enumerate(ds):
        tries += 1
    
        text = example['text']
        if min_val is not None and len(text) < min_val: continue
        if max_val is not None and len(text) > max_val: continue

        samples.append({
            "text": text,
            "url": example["url"],
            "timestamp": example["date"]
        })
        pbar.update(1)
        if len(samples) >= num_samples or (max_tries is not None and tries >= max_tries):
            break

    pbar.close()
    return samples


sample_dict = {
    SamplingFrom.COMMON_CRAWL: __sample_common_crawl,
    SamplingFrom.C4: __sample_c4,
    SamplingFrom.FINEWEB: __sample_fineweb
}
