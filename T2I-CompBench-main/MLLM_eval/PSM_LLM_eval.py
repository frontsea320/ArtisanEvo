import base64
import requests
import re
import argparse
import os
import json
import time
import sys
from tqdm import tqdm

# OpenAI API Key
# OpenAI API Key
# [FIX] Allow environment variables, fallback to hardcoded
api_key = os.getenv("OPENAI_API_KEY", "YOUR_API_KEY_HERE")
base_url = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1/")
target_model = os.getenv("OPENAI_MODEL", "gpt4o") # Keeping the model name default but variable can be same

if base_url.endswith('/'):
    base_url = base_url[:-1]


# Semantic Dimensions
DIMENSIONS = [
    "object", "color", "shape", "texture", "numeracy", 
    "spatial-relations", "Non-spatial-relations"
]

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation by Precision Semantic Match (PSM-LLM).")
    parser.add_argument(
        "--image_path",
        type=str,
        default="examples/",
        help="Path to the image to be evaluated.",
    )
    # Category is less relevant now as we do all dimensions, but keeping for compatibility or filtering if needed
    parser.add_argument(
        "--category",
        type=str,
        default="all", 
        help="Category filter (optional). Default 'all' runs full decomposition.",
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

# Removed: call_llm_json and decompose_prompt functions

def evaluate_dimension(image_base64, original_prompt, dim_key, dim_value):
    """Evaluate a single dimension using VLM."""
    if not dim_value or dim_value.lower() == "none":
        return None # Skip empty dimensions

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

    content_list = [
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

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    payload = {
        "model": target_model,
        "messages": [
            {
                "role": "user",
                "content": content_list
            }
        ],
        "max_completion_tokens": 1024
    }



    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            response = requests.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=60)
            response_json = response.json()
            
            # Log token usage
            if "usage" in response_json:
                usage = response_json["usage"]
                # Simple logging to stdout or file if needed
                # print(f"Token usage: {usage}")

            content = response_json["choices"][0]["message"]["content"]
            
            # Extract JSON
            # Try to find JSON block if wrapped in markdown
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group(0))
                return result
            else:
                # Fallback regex for score
                score_match = re.search(r'"score":\s*(\d+)', content)
                if score_match:
                    return {"score": int(score_match.group(1)), "explanation": content}
            
            print(f"Could not parse VLM response. Content length: {len(content)}")
            print(f"Full Response JSON: {json.dumps(response_json, indent=2)}")
            return {"score": 0, "explanation": "Parse Error"}

        except Exception as e:
            print(f"VLM Error (Attempt {attempt+1}): {e}")
            if 'response' in locals():
                try:
                    print(f"Response content: {response.text}")
                except:
                    pass
            time.sleep(5)
    
    return {"score": 0, "explanation": "Timeout/Error"}

def main():
    args = parse_args()
    
    try:
        image_path_total = os.path.join(args.image_path,"samples")
        if not os.path.exists(image_path_total):
             image_path_total = args.image_path
    except:
        image_path_total = args.image_path

    image_files = [f for f in os.listdir(image_path_total) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    # Sort by ID if possible
    try:
        image_files.sort(key=lambda x: int(x.split("_")[-1].split('.')[0]))
    except:
        image_files.sort()

    psm_llm_results = []
    
    # Load dataset
    dataset_path = args.dataset_path
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return
    with open(dataset_path, "r") as f:
        decompositions_db = json.load(f)

    # Output directory
    outpath = os.path.join(args.image_path, "psm_llm")
    os.makedirs(outpath, exist_ok=True)

    for i in tqdm(range(args.start, len(image_files), args.step), desc="PSM-LLM Processing"):
        img_filename = image_files[i]
        image_path = os.path.join(image_path_total, img_filename)
        
        # Extract prompt from filename (assuming format "prompt_id.png")
        prompt_name = img_filename.split("_")[0] 
        question_id = img_filename.split("_")[-1].split('.')[0]
        
        print(f"\nProcessing: {prompt_name} (ID: {question_id})")

        # 1. Look up Decomposition from dataset
        decomposition = decompositions_db.get(prompt_name)
        if not decomposition:
            # Robust Fuzzy Lookup: Normalize both prompt_name and keys
            def normalize(s):
                return "".join([c.lower() for c in s if c.isalnum()])
            
            target_norm = normalize(prompt_name)
            
            found = False
            for k, v in decompositions_db.items():
                if normalize(k) == target_norm:
                    decomposition = v
                    found = True
                    # print(f"Fuzzy match found: '{prompt_name}' -> '{k}'")
                    break
            
            # If still not found, try simple substring match (sometimes filename is truncated)
            if not found:
                 for k, v in decompositions_db.items():
                     if normalize(k).startswith(target_norm) or target_norm.startswith(normalize(k)):
                         decomposition = v
                         found = True
                         # print(f"Substring match found: '{prompt_name}' -> '{k}'")
                         break
            
            if not found:
                print(f"Skipping: Prompt not found in dataset. Searched for: '{prompt_name}'")
                print(f"Available keys (first 5): {list(decompositions_db.keys())[:5]}")
                continue
        
        # 2. Evaluate each dimension
        base64_img = encode_image(image_path)
        scores = {}
        total_score = 0
        count = 0

        for dim in DIMENSIONS:
            val = decomposition.get(dim)
            if isinstance(val, list):
                val = ", ".join([str(v) for v in val])
            
            if val and isinstance(val, str) and val.lower() != "none":
                res = evaluate_dimension(base64_img, prompt_name, dim, val)
                if res:
                    scores[dim] = res
                    total_score += res.get("score", 0)
                    count += 1
        
        avg_score = total_score / count if count > 0 else 0
        
        result_entry = {
            "question_id": int(question_id) if question_id.isdigit() else question_id,
            "image_path": image_path,
            "prompt": prompt_name,
            "decomposition": decomposition,
            "dimension_scores": scores,
            "average_score": avg_score
        }
        
        psm_llm_results.append(result_entry)

        # Save intermediate results
        with open(f"{outpath}/psm_llm_result_{args.start}_{args.step}.json", "w") as f:
            json.dump(psm_llm_results, f, indent=2)

    # Final Average
    if psm_llm_results:
        final_avg = sum(r["average_score"] for r in psm_llm_results) / len(psm_llm_results)
        print(f"Final Average Score: {final_avg}")
        with open(f"{outpath}/avg_score_{args.start}_{args.step}.txt", "w") as f:
            f.write(f"The average score is {final_avg}")

if __name__ == "__main__":
    main()
