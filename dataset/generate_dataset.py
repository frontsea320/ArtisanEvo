import os
import json
import argparse
import requests
import re
from tqdm import tqdm

# Configuration matches PSM_LLM_eval.py
API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_API_KEY_HERE")
BASE_URL = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
if BASE_URL.endswith('/'):
    BASE_URL = BASE_URL[:-1]
# Default matching PSM_LLM_eval.py
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-5")

# Metric Constraints from evaluation_prerequisites.md
CONSTRAINTS = {
    "2D_Spatial": [
        "on side of", "next to", "near", "on the left of", "on the right of", 
        "on the bottom of", "on the top of", "on top of"
    ],
    "3D_Spatial": [
        "in front of", "behind", "hidden"
    ],
    "Numeracy": [
        "one", "two", "three", "four", "five", "six", "seven", "eight"
    ],
    "Attributes": [
        "Must use 'Adjective Noun' pairs (e.g., 'red apple', 'wooden table')"
    ]
}

SYSTEM_PROMPT = f"""
You are a dataset generator for a Text-to-Image evaluation benchmark.
Your task is to generate complex prompts that simultaneously satisfy MULTIPLE evaluation criteria.

### Requirements for EACH generated prompt:
1. **2D Spatial Relation**: Must contain at least one phrase from: {CONSTRAINTS['2D_Spatial']}
2. **3D Spatial Relation**: Must contain at least one phrase from: {CONSTRAINTS['3D_Spatial']}
3. **Numeracy**: Must contain at least one number word from: {CONSTRAINTS['Numeracy']}
4. **Attributes**: Objects must be described with clear adjectives (color, texture, shape).

### Output Format:
Return a JSON object where the KEY is the Prompt Text, and the VALUE is the decomposition breakdown.
The structure must be EXACTLY as follows:

{{
    "Prompt Text Here": {{
        "object": "obj1, obj2",
        "color": "obj1: color; obj2: color",
        "shape": "obj1: shape",
        "texture": "obj1: texture",
        "numeracy": "number description",
        "spatial-relations": "description of all spatial relations",
        "Non-spatial-relations": "action or style description"
    }}
}}

### Example Prompt Logic:
"Three red apples in front of a blue book on the left of a green cup"
- Numeracy: "Three"
- 3D: "in front of"
- 2D: "on the left of"
- Attribute: "red", "blue", "green"

Generate diverse scenes (indoor, outdoor, fantasy, realistic).
Strictly valid JSON output only.
"""

def call_llm_generation(model_name, count=5):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    
    user_message = f"Please generate {count} distinct and complex prompts satisfying all the constraints."
    
    full_prompt = f"{SYSTEM_PROMPT}\n\nTask: {user_message}"
    
    payload = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": full_prompt}
        ],
        "max_completion_tokens": 10000
    }

    # 如果是 gpt-5 系列模型，添加降低推理的参数
    # if "gpt-5" in model_name:
    #     payload["reasoning"] = {"effort": "minimal"}

    try:
        response = requests.post(f"{BASE_URL}/chat/completions", headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        
        # Robust parsing
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
        else:
            # Try loading directly just in case
            return json.loads(content)
            
    except Exception as e:
        print(f"Error calling LLM: {e}")
        if 'content' in locals():
            print(f"Raw content: {content[:500]}...") # Print first 500 chars
        if 'response' in locals():
            # print(response.text) # Too verbose if error
            pass
        return {}

def main():
    parser = argparse.ArgumentParser(description="Generate complex T2I evaluation dataset.")
    parser.add_argument("--count", type=int, default=1000, help="Number of prompts to generate")
    parser.add_argument("--output", type=str, default="complexdata.json", help="Output JSON file path")
    parser.add_argument("--model", type=str, default=MODEL_NAME, help="OpenAI Model name")
    args = parser.parse_args()

    model_name = args.model

    print(f"Generating {args.count} complex prompts using {model_name}...")
    
    # Generate in batches if count is large to avoid context limits, 
    # but for simplicity we'll try one shot or small batches.
    # Let's do batches of 10.
    
    all_data = {}
    batch_size = 10
    remaining = args.count
    
    with tqdm(total=args.count) as pbar:
        while remaining > 0:
            current_batch = min(remaining, batch_size)
            batch_data = call_llm_generation(model_name, current_batch)
            
            if batch_data:
                all_data.update(batch_data)
                pbar.update(len(batch_data))
                remaining -= len(batch_data)
            else:
                print("Failed to generate batch, stopping.")
                break

    # Determine output path relative to script if not absolute
    output_path = args.output
    if not os.path.isabs(output_path):
        # Default to saving in the same directory as this script if name given
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if os.path.basename(output_path) == output_path:
             output_path = os.path.join(script_dir, output_path)
    
    # Save to file
    if os.path.exists(output_path):
        print(f"Updating existing file: {output_path}")
        try:
            with open(output_path, "r") as f:
                existing = json.load(f)
            existing.update(all_data)
            all_data = existing
        except Exception as e:
            print(f"Could not read existing file: {e}, overwriting.")

    with open(output_path, "w") as f:
        json.dump(all_data, f, indent=4)
    
    print(f"Successfully saved {len(all_data)} prompts to {output_path}")

if __name__ == "__main__":
    main()
