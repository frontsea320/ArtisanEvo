import os
import json
import shutil
from tqdm import tqdm
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_path = os.path.join(BASE_DIR, "dataset", "complexdata.json")


def main():
    # Configuration
    dataset_path = "Reinf_t2i/dataset/complexdata.json"
    image_dir = "Reinf_t2i/other_method/outputs/image_Hunyuan"
    
    # Check paths
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return
    if not os.path.exists(image_dir):
        print(f"Error: Image directory not found at {image_dir}")
        return

    # Load Dataset
    print(f"Loading dataset from {dataset_path}...")
    with open(dataset_path, "r") as f:
        dataset = json.load(f)
    
    prompts = list(dataset.keys())
    print(f"Found {len(prompts)} prompts.")

    renamed_count = 0
    missing_count = 0

    print("Renaming images...")
    for i, prompt_text in enumerate(tqdm(prompts)):
        # Determine source filename
        # Actual files are flux_0001.png, flux_0002.png ... (1-indexed, 4 digits zero-padded)
        source_filename = f"hunyuan_{i+1:04d}.png"


        source_path = os.path.join(image_dir, source_filename)
        
        if not os.path.exists(source_path):
             # print(f"Missing source image for index {i}: {source_filename}")
             missing_count += 1
             continue

        # Construct target filename
        # Logic matches generate_images.py
        safe_prompt_name = prompt_text.replace("/", "_").replace("\\", "_")
        # Truncate to avoid filesystem limits (255 chars usually)
        # Reserve ~10 chars for suffix "_XXXX.png"
        max_len = 240
        safe_prompt_name = safe_prompt_name[:max_len]
        
        target_filename = f"{safe_prompt_name}_{i}.png"
        target_path = os.path.join(image_dir, target_filename)
        
        # Rename
        if source_path != target_path:
            shutil.move(source_path, target_path)
            renamed_count += 1
            
    print(f"Finished. Renamed {renamed_count} images.")
    if missing_count > 0:
        print(f"Skipped {missing_count} missing images.")

if __name__ == "__main__":
    main()
