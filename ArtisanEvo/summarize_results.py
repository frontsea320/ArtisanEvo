
import os
import json
import argparse
import glob
import numpy as np
from pathlib import Path

def parse_json_safe(path):
    try:
        with open(path, "r") as f:
            content = f.read()
            # Fix potential trailing garbage like " #"
            if content.strip().endswith("#"):
                content = content.replace(" #", "")
            return json.loads(content)
    except Exception as e:
        # print(f"Failed to parse {path}: {e}")
        return None

def get_metrics_from_log(log_path):
    try:
        data = parse_json_safe(log_path)
        if not data or not isinstance(data, list):
            return None
            
        # Find individual with max fitness
        best_ind = max(data, key=lambda x: x.get("fitness", -1))
        return best_ind.get("metrics", {})
    except Exception as e:
        # print(f"Error reading log {log_path}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Summarize ArtisanEvo results.")
    parser.add_argument("--target_dir", type=str, required=True, help="Path to the directory containing runs/prompts (e.g. output/complexdata_part_04)")
    args = parser.parse_args()
    
    target_path = Path(args.target_dir)
    if not target_path.exists():
        print(f"Directory not found: {target_path}")
        return

    # Find all prompt directories
    # Structure: target_dir/run_X/prompt_Y
    # Or just target_dir/prompt_Y if run is target
    # We'll generic search for prompt_* directories
    prompt_dirs = glob.glob(str(target_path / "**" / "prompt_*"), recursive=True)
    prompt_dirs = [p for p in prompt_dirs if os.path.isdir(p)]
    
    metrics_acc = {
        "VQA": [],
        "2D_Spatial": [],
        "3D_Spatial": [],
        "CLIP_Similarity": [],
        "Numeracy": [],
        "PSM-LLM": []
    }
    
    count = 0
    missing = 0
    
    details = {}

    for p_dir in prompt_dirs:
        p_path = Path(p_dir)
        prompt_id = p_path.name
        
        metrics = None
        
        # 1. Try prompt_result.json
        res_file = p_path / "prompt_result.json"
        if res_file.exists():
            data = parse_json_safe(res_file)
            if data and "metrics" in data:
                metrics = data["metrics"]
                # print(f"Found prompt_result for {prompt_id}")
        
        # 2. Fallback to evolution_log.json
        if not metrics:
            log_file = p_path / "evolution_log.json"
            if log_file.exists():
                metrics = get_metrics_from_log(log_file)
                # if metrics:
                    # print(f"Recovered {prompt_id} from evolution_log")

        if metrics:
            count += 1
            details[prompt_id] = metrics
            for k in metrics_acc:
                if k in metrics:
                    # Handle "No results" or strings
                    val = metrics[k]
                    if isinstance(val, (int, float)):
                        metrics_acc[k].append(val)
        else:
            missing += 1
            # print(f"No metrics found for {prompt_id}")

    # Calculate Averages
    averages = {}
    for k, v in metrics_acc.items():
        if v:
            averages[k] = sum(v) / len(v)
        else:
            averages[k] = 0.0

    print(f"Processed {count} prompts. ({missing} missing/failed)")
    print("Averages:")
    print(json.dumps(averages, indent=4))
    
    # Save output
    out_file = target_path / "summary_results.json"
    # Sort details by key (prompt ID)
    def natural_sort_key(s):
        import re
        return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

    sorted_details = dict(sorted(details.items(), key=lambda item: natural_sort_key(item[0])))

    final_data = {
        "averages": averages,
        "details": sorted_details
    }
    
    with open(out_file, "w") as f:
        json.dump(final_data, f, indent=4)
        
    print(f"Saved summary to {out_file}")

if __name__ == "__main__":
    main()
