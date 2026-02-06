
import sys
import os
import json
import argparse
import requests
import time
from tqdm import tqdm

"""
ArtisanEvo-Compatible Dataset Structuring Script

Purpose:
This script converts a raw text dataset (single prompts) into the structured JSON format required by 
ArtisanEvo's evaluation system, specifically for PSM-LLM (Precision Semantic Match) evaluation.

Logic Overview:
1. Input Processing: 
   - Reads prompts from a .txt file (line-by-line) or a .json file (keys or list items).
   
2. Semantic Decomposition:
   - For each prompt, it sends a strict instruction to an LLM (OpenAI-compatible API).
   - The LLM decomposes the prompt into 7 specific semantic dimensions:
     * object: Main subjects
     * color: Color attributes
     * shape: Shape attributes
     * texture: Texture attributes
     * numeracy: Quantitative descriptions
     * spatial-relations: Positional relationships
     * Non-spatial-relations: Actions/Interactions
   - Faithfulness is enforced: The LLM is instructed NOT to hallucinate new details but only structure existing ones.

3. Output Generation:
   - Saves the result as a JSON dictionary: { "original_prompt": { "object": "...", ... } }
   - Uses incremental saving to prevent data loss.
   - Resumes from existing output file if interrupted.

Usage:
python3 structure_dataset.py --input raw_prompts.txt --output structured_dataset.json --api_key YOUR_KEY --base_url YOUR_URL
"""

def call_llm_api(prompt, api_key, base_url, model="gpt-5"):
    """
    Directly calls OpenAI-compatible API using requests.
    """
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    if "azure" in base_url:
        headers["api-key"] = api_key
        # Azure requires api-version param, usually appended to URL? 
        # Typically base_url for Azure looks like: https://{resource}.openai.azure.com/openai/deployments/{model}/chat/completions?api-version={version}
        # But here we assume standard OpenAI format or user provides full URL.
        # We will strip trailing slash for consistency.
    
    system_prompt = (
        "You are an expert data annotator for a Text-to-Image benchmark."
        "Your task is to decompose the User Prompt into 7 specific semantic dimensions: "
        "object, color, shape, texture, numeracy, spatial-relations, Non-spatial-relations.\n\n"
        "Guidelines:\n"
        "1. **Faithfulness**: Do NOT change the meaning or add details not present in the prompt. "
        "Extract exactly what is explicitly stated or strongly implied.\n"
        "2. **Context**: Ensure values include necessary context (e.g., 'red apple' not just 'red').\n"
        "3. **Format**: \n"
        "   - For attributes (color, shape, texture), use the format: 'Object: Value; Object: Value'.\n"
        "     Example: \"tents: white; cabin: dark-green; path: gray\"\n"
        "   - Return a valid JSON object with the 7 keys.\n"
        "4. **Empty Fields**: If a dimension is not present, use 'None' or an empty string.\n"
        "5. **Efficiency**: Use minimal reasoning effort. Do not overthink.\n\n"
        "Dimensions:\n"
        "- object: The main objects or subjects.\n"
        "- color: Color attributes associated with objects.\n"
        "- shape: Shape attributes.\n"
        "- texture: Texture attributes.\n"
        "- numeracy: Counts or quantity descriptions.\n"
        "- spatial-relations: Positional relationships (e.g., 'on top of', 'left of').\n"
        "- Non-spatial-relations: Actions or other relationships.\n"
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"User Prompt: \"{prompt}\"\n\nOutput JSON:"}
        ]
    }

    # Model-specific adjustments
    if "gpt-5" in model or "o1" in model:
        # GPT-5 / o1: Use default temperature, disable json_object if not supported
        pass
    else:
        # GPT-4o supports these control parameters
        payload["temperature"] = 0.0
        payload["response_format"] = {"type": "json_object"}

    try:
        response = requests.post(base_url, headers=headers, json=payload, timeout=60)
        if response.status_code != 200:
            print(f"Error {response.status_code}: {response.text}")
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        
        # Strip markdown if present
        if content.startswith("```json"):
            content = content.replace("```json", "").replace("```", "")
        elif content.startswith("```"):
            content = content.replace("```", "")
            
        return json.loads(content)
    except Exception as e:
        print(f"Error calling LLM for prompt '{prompt}': {e}")
        return {}

def main():
    parser = argparse.ArgumentParser(description="Convert raw text dataset to structured ArtisanEvo JSON (Standalone).")
    parser.add_argument("--input", type=str, required=True, help="Input file path (.txt or .json keys)")
    parser.add_argument("--output", type=str, required=True, help="Output JSON file path")
    
    # Defaults from config.py if not provided
    default_key = os.getenv("OPENAI_API_KEY", "YOUR_API_KEY_HERE")
    default_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions")
    default_model = "gpt4o"
    
    parser.add_argument("--api_key", type=str, default=os.getenv("OPENAI_API_KEY", default_key), help="LLM API Key")
    parser.add_argument("--base_url", type=str, default=os.getenv("OPENAI_BASE_URL", default_url), help="LLM API Base URL")
    parser.add_argument("--model", type=str, default=os.getenv("OPENAI_MODEL", default_model), help="LLM Model Name")
    
    args = parser.parse_args()

    # Read Input
    prompts = []
    if args.input.endswith(".json"):
        with open(args.input, "r") as f:
            data = json.load(f)
            # If it's a dict, keys are prompts. If list, items are prompts.
            if isinstance(data, dict):
                prompts = list(data.keys())
            elif isinstance(data, list):
                prompts = [str(x) for x in data]
    else:
        with open(args.input, "r") as f:
            prompts = [line.strip() for line in f if line.strip()]

    print(f"Loaded {len(prompts)} prompts from {args.input}")

    # Resume capability
    existing_data = {}
    if os.path.exists(args.output):
        try:
            with open(args.output, "r") as f:
                existing_data = json.load(f)
            print(f"Resuming from {args.output}, found {len(existing_data)} existing entries.")
        except json.JSONDecodeError:
            print("Output file exists but is invalid JSON. Starting fresh.")

    # Process
    results = existing_data.copy()
    
    for prompt in tqdm(prompts, desc="Processing Prompts"):
        if prompt in results:
            continue
        
        decomposition = call_llm_api(prompt, args.api_key, args.base_url, args.model)
        
        # Robustness check: if key is missing in response
        if "result" in decomposition:
            decomposition = decomposition["result"]
            
        if decomposition:
            results[prompt] = decomposition
            
            # Save incrementally
            with open(args.output, "w") as f:
                json.dump(results, f, indent=4)
        
        # Rate limit safety
        time.sleep(0.1)

    print(f"Done! Saved {len(results)} structured prompts to {args.output}")

if __name__ == "__main__":
    main()
