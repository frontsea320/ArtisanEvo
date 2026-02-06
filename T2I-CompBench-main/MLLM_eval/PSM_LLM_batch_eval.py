
import base64
import requests
import re
import argparse
import os
import json
import time
import sys
from tqdm import tqdm

# Configuration
# Allow environment variables, fallback to hardcoded (same as PSM_LLM_eval.py)
api_key = os.getenv("OPENAI_API_KEY", "YOUR_API_KEY_HERE")
base_url = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1/")
target_model = os.getenv("OPENAI_MODEL", "gpt4o")

if base_url.endswith('/'):
    base_url = base_url[:-1]

DIMENSIONS = [
    "object", "color", "shape", "texture", "numeracy", 
    "spatial-relations", "Non-spatial-relations"
]

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation by Batch PSM-LLM.")
    parser.add_argument(
        "--image_path",
        type=str,
        default="examples/",
        help="Path to the image to be evaluated.",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start index of the image to be evaluated.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="../dataset/prompt_decompositions.json", 
        help="Path to the json file containing pre-computed prompt decompositions.",
    )
    parser.add_argument(
        "--step",
        type=int, 
        default=10, 
        help="Number of images to step.",
    )
    return parser.parse_args()

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def parse_json_response(content):
    try:
        # Clean markdown code blocks
        content = re.sub(r'```json\s*', '', content, flags=re.IGNORECASE)
        content = re.sub(r'```', '', content)
        
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
        return json.loads(content)
    except:
        return None

def evaluate_batch(image_base64, prompt_name, decomposition):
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
        return {}, 0

    system_prompt = (
        f"You are a HIGHLY CRITICAL and SKEPTICAL AI assistant evaluating how well an image matches multiple aspects of a text prompt.\n"
        f"Original Prompt: \"{prompt_name}\"\n\n"
        f"Aspects to Evaluate:\n{aspects_text}\n"
        f"Task: Scrutinize the image with EXTREME STRICTNESS to determine if EACH aspect is correctly depicted.\n"
        f"Adopt a 'guilty until proven innocent' mindset. If a detail is unclear, ambiguous, or slightly off, PENALIZE IT.\n"
        f"DO NOT GIVE HIGH SCORES EASILY. 100 is for perfection only.\n\n"
        f"Scoring Rubric (Apply to EACH aspect):\n"
        f"100: Flawless match. NO ambiguity. NO style deviations. Absolutely perfect.\n"
        f"80: Very Good. Matches well but has tiny, almost unnoticeable imperfections.\n"
        f"60: Passable. Recognizable but has clear, visible flaws.\n"
        f"40: Poor. Significant errors (wrong color, distorted shape, missing parts).\n"
        f"20: Very Poor. Barely recognizable or contradicts the prompt.\n"
        f"0: Completely wrong or missing.\n\n"
        f"Output a JSON object where keys are the aspect names (lowercase: {', '.join(active_dims)}) and values are objects with 'score' (int) and 'explanation' (string).\n"
        f"Example: {{\"color\": {{\"score\": 60, \"explanation\": \"The red is too faded...\"}}, ...}}\n"
        f"IMPORTANT: Output strictly JSON."
    )

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    payload = {
        "model": target_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": system_prompt
                    }
                ]
            }
        ],
        "max_completion_tokens": 4096
    }

    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            response = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=60)
            response_json = response.json()
            
            if "error" in response_json:
                print(f"API Error: {response_json['error']}")
                time.sleep(2)
                continue

            finish_reason = response_json["choices"][0].get("finish_reason", "unknown")
            if finish_reason != "stop":
                 print(f"Warning: finish_reason is '{finish_reason}'")

            content = response_json["choices"][0]["message"]["content"]
            data = parse_json_response(content)
            
            scores = {}
            total_matches = 0
            
            if data:
                for dim in active_dims:
                    # Robust key lookup
                    dim_data = None
                    for k in data:
                        if k.lower() == dim.lower():
                            dim_data = data[k]
                            break
                    
                    if dim_data and isinstance(dim_data, dict) and "score" in dim_data:
                        scores[dim] = dim_data
                        total_matches += 1
                    elif dim_data and isinstance(dim_data, int):
                        scores[dim] = {"score": dim_data, "explanation": "No explanation provided"}
                        total_matches += 1
            
            if total_matches > 0:
                avg_score = sum(s["score"] for s in scores.values()) / len(scores)
                return scores, avg_score
            else:
                print(f"Failed to parse any valid scores. Raw content: {repr(content)}")
                if data:
                    print(f"Parsed keys: {list(data.keys())}, Expected: {active_dims}")
                
        except Exception as e:
            print(f"Batch VLM Error (Attempt {attempt+1}): {e}")
            time.sleep(2)
            
    return {}, 0

def main():
    args = parse_args()
    
    # Path handling
    try:
        image_path_total = os.path.join(args.image_path, "samples")
        if not os.path.exists(image_path_total):
             image_path_total = args.image_path
    except:
        image_path_total = args.image_path

    # List Images
    image_files = [f for f in os.listdir(image_path_total) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    try:
        image_files.sort(key=lambda x: int(x.split("_")[-1].split('.')[0]))
    except:
        image_files.sort()

    # Load Dataset
    dataset_path = args.dataset_path
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return
    with open(dataset_path, "r") as f:
        decompositions_db = json.load(f)

    # Output Dir
    outpath = os.path.join(args.image_path, "psm_llm")
    os.makedirs(outpath, exist_ok=True)
    
    psm_results = []
    
    for i in tqdm(range(args.start, len(image_files), args.step), desc="Batch PSM Processing"):
        img_filename = image_files[i]
        image_full_path = os.path.join(image_path_total, img_filename)
        
        # Prompt matching logic
        prompt_name = img_filename.split("_")[0] 
        question_id = img_filename.split("_")[-1].split('.')[0]
        
        decomposition = decompositions_db.get(prompt_name)
        if not decomposition:
            # Fuzzy match
             for k, v in decompositions_db.items():
                 if k in img_filename or img_filename.startswith(k[:20]): # Simple fuzzy
                     decomposition = v
                     break
        
        if not decomposition:
            continue
            
        print(f"\nProcessing: {prompt_name} (ID: {question_id})")
        
        base64_img = encode_image(image_full_path)
        dim_scores, avg_score = evaluate_batch(base64_img, prompt_name, decomposition)
        
        result_entry = {
            "question_id": int(question_id) if question_id.isdigit() else question_id,
            "image_path": image_full_path,
            "prompt": prompt_name,
            "dimension_scores": dim_scores,
            "average_score": avg_score
        }
        
        psm_results.append(result_entry)
        
        # Incremental Save
        with open(f"{outpath}/psm_llm_batch_result_{args.start}_{args.step}.json", "w") as f:
            json.dump(psm_results, f, indent=2)
            
    # Final Avg
    if psm_results:
        final_avg = sum(r["average_score"] for r in psm_results) / len(psm_results)
        print(f"Final Batch Average Score: {final_avg}")
        with open(f"{outpath}/batch_avg_score_{args.start}_{args.step}.txt", "w") as f:
            f.write(f"The average score is {final_avg}")

if __name__ == "__main__":
    main()
