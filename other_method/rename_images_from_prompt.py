import os
import json
import shutil
import argparse
from tqdm import tqdm
from pathlib import Path

def normalize_filename(name):
    """Normalize prompt to be safe filename, matching generic logic."""
    # This logic must match how the original images were named if they were named by prompt.
    # Usually: replace / with _, truncate len.
    safe_name = name.replace("/", "_").replace("\\", "_")
    # We might need fuzzy matching if truncation logic is unknown, 
    # but let's assume standard simple normalization first.
    return safe_name

def main():
    parser = argparse.ArgumentParser(description="Rename images from prompt-based name to ID-based name.")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing images to rename")
    parser.add_argument("--dataset", type=str, default="../dataset/complexdata.json", help="Path to dataset JSON")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        print(f"Error: Directory {image_dir} does not exist.")
        return

    # Load dataset to get correct Order and IDs
    with open(args.dataset, "r") as f:
        dataset = json.load(f)
    
    # Dataset keys are prompts. 
    # We assume the user wants to map: 
    #   Existing File: "Two cats sitting on... .png"
    #   Target File:   "Two cats sitting on..._0001.png" (or whatever ID)
    
    # Get list of all png/jpg files
    files = sorted(list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg")))
    print(f"Found {len(files)} images in {image_dir}")
    
    if len(files) == 0:
        return

    # 1. Strategy: If filenames ALREADY match prompts, we just append ID?
    # Or do we assume the files are ALREADY in correct order (1..1000) and just messed up names?
    # "按照prompt前xxx字符去命名" implies filenames ~= prompt text.
    
    prompts = list(dataset.keys())
    
    renamed_count = 0
    skipped_count = 0
    
    print("Renaming...")
    
    # Method: Iterate structure prompts, find matching file
    for i, prompt in enumerate(tqdm(prompts)):
        # Calculate expected "ID" part
        # Evaluation often expects 0-indexed or 1-indexed? 
        # T2I-CompBench usually parses the last integer number.
        # Let's use 1-based index (1..1000) for safety/standard visual, 
        # unless previous tools used 0. existing tools seem to use i+1.
        
        # We need to find which file corresponds to this prompt.
        # Heuristic: The filename starts with the first N chars of the prompt.
        
        # Simplify both for comparison
        clean_prompt = normalize_filename(prompt)
        
        # Find match
        match = None
        for f in files:
            # Check if filename is a prefix of prompt or prompt is prefix of filename?
            # Usually filename is truncated prompt.
            f_stem = f.stem # filename without extension
            
            # Check if filename is a prefix of the prompt (handling truncation)
            # And ensure filename is not too short to avoid false positives
            if len(f_stem) > 10 and clean_prompt.startswith(f_stem): 
                match = f
                break
                
        if match:
            # Found a candidate
            # Extension
            ext = match.suffix
            
            # Target name: prompt_snippet_ID.png
            # We construct a clean target name.
            # Truncate prompt to safe length
            safe_p = clean_prompt[:150] # Keep it reasonably long but safe
            
            # Target format: prompt_ID.png
            # Using 4-digit ID for sorting: _0001
            # Note: eval scripts split by "_" and take last part.
            target_name = f"{safe_p}_{i+1:04d}{ext}"
            target_path = image_dir / target_name
            
            if match != target_path:
                try:
                    shutil.move(match, target_path)
                    renamed_count += 1
                    # Remove from files list to avoid double matching (greedy)
                    files.remove(match)
                except Exception as e:
                    print(f"Error renaming {match}: {e}")
            else:
                # Already named correctly (?)
                pass
        else:
            skipped_count += 1
            # print(f"Warning: No matching image found for prompt {i+1}: {prompt[:50]}...")

    print(f"Renamed {renamed_count} images.")
    print(f"Skipped/Not Found {skipped_count} prompts.")

if __name__ == "__main__":
    main()
