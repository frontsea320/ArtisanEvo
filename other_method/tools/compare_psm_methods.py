
import os
import json
import argparse
import base64
import random
import requests
import re
import time
from tqdm import tqdm
from pathlib import Path

# Configuration (Hardcoded as requested)
API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_API_KEY_HERE")
BASE_URL = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1/")
TARGET_MODEL = "gpt4o"

if BASE_URL.endswith('/'):
    BASE_URL = BASE_URL[:-1]

DIMENSIONS = [
    "object", "color", "shape", "texture", "numeracy", 
    "spatial-relations", "Non-spatial-relations"
]

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def call_llm(messages):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    payload = {
        "model": TARGET_MODEL,
        "messages": messages,
        "max_completion_tokens": 1024,
        "temperature": 0.0 # Strict determinism preferred for eval
    }
    
    for attempt in range(3):
        try:
            response = requests.post(f"{BASE_URL}/chat/completions", headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f" LLM Call Failed (Attempt {attempt+1}): {e}")
            time.sleep(2)
    return None

def parse_json_response(content):
    try:
        # Try finding JSON block
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
        return json.loads(content)
    except:
        return None

# ================= METHOD A: SEQUENTIAL (One by One) =================
# Reusing logic from PSM_LLM_eval.py

def evaluate_dimension_sequential(image_base64, original_prompt, dim_key, dim_value):
    system_prompt = (
        f"You are a highly critical AI assistant evaluating how well an image matches a specific aspect of a text prompt.\n"
        f"Original Prompt: \"{original_prompt}\"\n"
        f"Aspect to Evaluate: [{dim_key.upper()}] -> \"{dim_value}\"\n\n"
        f"Task: Scrutinize the image and determine if the [{dim_key.upper()}] described as \"{dim_value}\" is correctly depicted.\n"
        f"Be extremely strict. Penalize even minor discrepancies.\n"
        f"Scoring Rubric:\n"
        f"100: Flawless match. No ambiguity. Every detail is perfect.\n"
        f"80: Very Good. Matches well but has insignificant imperfections (e.g., slight style deviation).\n"
        f"60: Passable. Recognizable but has clear flaws (e.g., wrong shade of color, slightly distorted shape).\n"
        f"40: Poor. Significant errors (e.g., wrong color family, object cut off or heavily distorted).\n"
        f"20: Very Poor. Barely recognizable or contradicts the prompt (e.g., green apple instead of red).\n"
        f"0: Completely wrong or missing.\n\n"
        f"Provide your response in JSON format with keys: 'score' (integer) and 'explanation' (string).\n"
        f"IMPORTANT: Do not use chain of thought or internal reasoning. Be extremely concise. Output strictly JSON."
    )

    messages = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
            {"type": "text", "text": system_prompt}
        ]}
    ]
    
    resp = call_llm(messages)
    if not resp:
        return 0
        
    content = resp["choices"][0]["message"]["content"]
    data = parse_json_response(content)
    if data and "score" in data:
        return data["score"]
    
    # Fallback regex
    score_match = re.search(r'"score":\s*(\d+)', content)
    if score_match:
        return int(score_match.group(1))
    return 0

def run_sequential_eval(image_path, decomposition, prompt_name):
    base64_img = encode_image(image_path)
    scores = {}
    
    start_time = time.time()
    for dim in DIMENSIONS:
        val = decomposition.get(dim)
        if isinstance(val, list):
            val = ", ".join([str(v) for v in val])
            
        if val and isinstance(val, str) and val.lower() != "none":
            # print(f"    [Seq] Checking {dim}...")
            score = evaluate_dimension_sequential(base64_img, prompt_name, dim, val)
            scores[dim] = score
            
    duration = time.time() - start_time
    avg = sum(scores.values()) / len(scores) if scores else 0
    return scores, avg, duration

# ================= METHOD B: BATCH (All in One) =================

def run_batch_eval(image_path, decomposition, prompt_name):
    base64_img = encode_image(image_path)
    
    # Construct Batch Prompt
    aspects_text = ""
    active_dims = []
    
    for dim in DIMENSIONS:
        val = decomposition.get(dim)
        if isinstance(val, list):
            val = ", ".join([str(v) for v in val])
        
        if val and isinstance(val, str) and val.lower() != "none":
            aspects_text += f"- {dim.upper()}: \"{val}\"\n"
            active_dims.append(dim)
            
    if not active_dims:
        return {}, 0, 0

    system_prompt = (
        f"You are a highly critical AI assistant evaluating how well an image matches multiple aspects of a text prompt.\n"
        f"Original Prompt: \"{prompt_name}\"\n\n"
        f"Aspects to Evaluate:\n{aspects_text}\n"
        f"Task: Scrutinize the image and determine if EACH aspect is correctly depicted.\n"
        f"Be extremely strict. Penalize even minor discrepancies.\n\n"
        f"Scoring Rubric (Apply to EACH aspect):\n"
        f"100: Flawless match. No ambiguity.\n"
        f"80: Very Good. Insignificant imperfections.\n"
        f"60: Passable. Clear flaws.\n"
        f"40: Poor. Significant errors.\n"
        f"20: Very Poor. Barely recognizable.\n"
        f"0: Completely wrong or missing.\n\n"
        f"Output a JSON object where keys are the aspect names (lowercase: {', '.join(active_dims)}) and values are objects with 'score' (int) and 'explanation' (string).\n"
        f"Example: {{\"color\": {{\"score\": 80, \"explanation\": \"...\"}}, ...}}\n"
        f"IMPORTANT: Output strictly JSON."
    )
    
    messages = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}},
            {"type": "text", "text": system_prompt}
        ]}
    ]
    
    start_time = time.time()
    resp = call_llm(messages)
    duration = time.time() - start_time
    
    scores = {}
    if resp:
        content = resp["choices"][0]["message"]["content"]
        data = parse_json_response(content)
        if data:
            for dim in active_dims:
                # Handle flexible keys (sometimes LLM capitalizes)
                dim_data = None
                for k in data:
                    if k.lower() == dim.lower():
                        dim_data = data[k]
                        break
                
                if dim_data and isinstance(dim_data, dict) and "score" in dim_data:
                    scores[dim] = dim_data["score"]
                elif dim_data and isinstance(dim_data, int): # Sometimes returns direct int
                    scores[dim] = dim_data
                else:
                    scores[dim] = 0 # Failed to parse specific dim
        else:
            print("[Batch] Failed to parse JSON response")
            # print(content)

    avg = sum(scores.values()) / len(scores) if scores else 0
    return scores, avg, duration

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, default="outputs/gpt-image-1-mini")
    parser.add_argument("--dataset", type=str, default="../dataset/Structured Semantic Prompt.json")
    parser.add_argument("--num", type=int, default=10)
    args = parser.parse_args()
    
    # Resolve Paths
    script_dir = Path(__file__).parent.absolute()
    root_dir = script_dir.parent.parent # Reinf_t2i
    
    # Handle relative paths assumes running from repo root or other_method
    if os.path.exists(args.image_dir):
        img_dir = Path(args.image_dir)
    else:
        img_dir = root_dir / "other_method" / args.image_dir
        
    # Check dataset
    if os.path.exists(args.dataset):
        data_path = Path(args.dataset)
    elif os.path.exists(root_dir / "dataset" / "Structured Semantic Prompt.json"):
         data_path = root_dir / "dataset" / "Structured Semantic Prompt.json"
    else:
         # Fallback to T2I path for decomposition json
         data_path = root_dir / "dataset" / "prompt_decompositions.json"
         
    if not img_dir.exists():
        print(f"Error: Image dir {img_dir} not found.")
        return
        
    print(f"Loading dataset from {data_path}...")
    with open(data_path, "r") as f:
        dataset = json.load(f)

    # Gather images
    all_images = list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg"))
    if not all_images:
        # try evaluating samples folder if exists
        if (img_dir / "samples").exists():
             all_images = list((img_dir / "samples").glob("*.png"))
             
    if not all_images:
        print("No images found.")
        return
        
    # Select Random Samples
    selected_images = random.sample(all_images, min(len(all_images), args.num))
    print(f"Selected {len(selected_images)} images for comparison.\n")
    
    results = []
    
    print(f"{'Image':<30} | {'Seq Avg':<10} | {'Batch Avg':<10} | {'Seq Time':<10} | {'Batch Time':<10}")
    print("-" * 90)
    
    total_seq_time = 0
    total_batch_time = 0
    
    for img_path in selected_images:
        # Extract Prompt Key
        # Filename format: prompt_name_id.png or just prompt_name.png
        # Try simple name matching
        filename = img_path.stem
        prompt_key = filename.split("_")[0]
        
        # Fuzzy lookup logic from original script
        decomposition = dataset.get(prompt_key)
        
        # Simplified lookup for this script (assuming filenames match generally)
        if not decomposition:
             for k, v in dataset.items():
                 if k in filename or filename in k:
                     decomposition = v
                     break
        
        if not decomposition:
            # print(f"Skipping {filename}: No decomposition found.")
            continue
            
        # Run Method A
        seq_scores, seq_avg, seq_dur = run_sequential_eval(img_path, decomposition, prompt_key)
        
        # Run Method B
        batch_scores, batch_avg, batch_dur = run_batch_eval(img_path, decomposition, prompt_key)
        
        total_seq_time += seq_dur
        total_batch_time += batch_dur
        
        print(f"{filename[:28]:<30} | {seq_avg:<10.2f} | {batch_avg:<10.2f} | {seq_dur:<10.2f}s | {batch_dur:<10.2f}s")
        
        results.append({
            "image": filename,
            "sequential": {"scores": seq_scores, "average": seq_avg, "time": seq_dur},
            "batch": {"scores": batch_scores, "average": batch_avg, "time": batch_dur}
        })
        
    print("-" * 90)
    print(f"Total Time: Seq={total_seq_time:.2f}s, Batch={total_batch_time:.2f}s")
    print(f"Speedup: {total_seq_time/total_batch_time:.2f}x")
    
    # Save Report
    out_file = img_dir / "comparison_report.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nDetailed report saved to {out_file}")

if __name__ == "__main__":
    main()
