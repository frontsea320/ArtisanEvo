import os
import json
import argparse
import requests
import base64
from tqdm import tqdm

# Configuration
# Defaults from ArtisanEvo/config.py
DEFAULT_API_KEY = os.getenv("VLM_API_KEY", "YOUR_API_KEY_HERE")
DEFAULT_BASE_URL = os.getenv("VLM_BASE_URL", "https://api.openai.com/v1/images/generations")
DEFAULT_MODEL = "gpt-image-1-mini"

def generate_image(prompt, model_name, output_full_path):
    # Determine API Key and URL
    api_key = DEFAULT_API_KEY
    base_url = DEFAULT_BASE_URL
    
    # Logic to handle URL structure just like ArtisanEvo
    # If using Azure and base_url is the full endpoint, use it directly.
    url = base_url
    # If base_url is just the root (e.g. ends in /v1/), append path.
    if not url.endswith("generations") and "images" not in url:
        url = f"{base_url.rstrip('/')}/images/generations"

    # ArtisanEvo uses Authorization header for this endpoint (based on config LLM_API_TYPE default)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # Payload matching ArtisanEvo (no response_format, default is url)
    payload = {
        "model": model_name,
        "prompt": prompt,
        "n": 1,
        "size": "1024x1024",
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        
        # Handle response (URL or b64)
        image_data = None
        if 'data' in data and len(data['data']) > 0:
            item = data['data'][0]
            if 'b64_json' in item:
                image_data = base64.b64decode(item['b64_json'])
            elif 'url' in item:
                # Download form URL
                img_url = item['url']
                # print(f"Downloading from {img_url[:50]}...")
                img_resp = requests.get(img_url)
                img_resp.raise_for_status()
                image_data = img_resp.content
        
        if image_data:
            with open(output_full_path, "wb") as f:
                f.write(image_data)
            return True
        else:
            print(f"No image data in response for prompt: {prompt[:30]}...")
            return False
            
    except Exception as e:
        print(f"Error generating image for prompt '{prompt[:30]}...': {e}")
        # print(response.text)
        return False

    return False

def main():
    parser = argparse.ArgumentParser(description="Generate images from dataset prompts.")
    parser.add_argument("--dataset", type=str, default="../dataset/Structured Semantic Prompt.json", help="Path to input dataset JSON")
    parser.add_argument("--method", type=str, default=DEFAULT_MODEL, help="Method name for output directory")
    parser.add_argument("--count", type=int, default=None, help="Limit number of images to generate")
    args = parser.parse_args()

    # Setup output directory
    # Structure: other_method/outputs/{method_name}/
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, "outputs", args.method)
    os.makedirs(output_dir, exist_ok=True)

    # Load Dataset
    dataset_path = args.dataset
    if not os.path.isabs(dataset_path):
        dataset_path = os.path.join(script_dir, dataset_path)
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return

    with open(dataset_path, "r") as f:
        dataset = json.load(f)

    print(f"Loaded {len(dataset)} prompts from {os.path.basename(dataset_path)}")
    print(f"Saving outputs to {output_dir}")

    prompts = list(dataset.keys())
    if args.count:
        prompts = prompts[:args.count]

    success_count = 0
    
    # Iterate prompts
    for i, prompt_text in enumerate(tqdm(prompts)):
        # Construct filename similar to eval codebase expectations: {prompt_prefix}_{id}.png
        # BUT eval codebase expects filename to contain prompt prefix.
        # Prompt: "A red apple..." -> File: "A red apple..._00.png"
        # Truncate prompt for filename to stay sane, but code lookup uses split('_')[0].
        # So filename needs to START with prompt text.
        
        # Clean prompt for filename
        safe_prompt_name = prompt_text.replace("/", "_").replace("\\", "_")
        # Ensure it's not too long for filesystem (max 255 usually)
        # Reserve space for suffix "_0000.png"
        max_len = 240
        safe_prompt_name = safe_prompt_name[:max_len]
        
        # ID: Use index i (formatted)
        filename = f"{safe_prompt_name}_{i}.png"
        output_path = os.path.join(output_dir, filename)
        
        if os.path.exists(output_path):
            # Check if file is valid (not empty)
            if os.path.getsize(output_path) > 0:
                tqdm.write(f"Skipping existing: {filename}")
                success_count += 1
                continue
            else:
                print(f"Found empty file {filename}, re-generating...")
            
        if generate_image(prompt_text, args.method, output_path):
            success_count += 1
            
    print(f"Finished. Generated {success_count}/{len(prompts)} images.")

if __name__ == "__main__":
    main()
