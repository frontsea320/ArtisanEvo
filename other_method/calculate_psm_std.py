import os
import json
import math
from glob import glob

BASE_DIR = "outputs"

def calculate_stats(scores):
    if not scores:
        return 0.0, 0.0
    n = len(scores)
    mean = sum(scores) / n
    variance = sum([(x - mean) ** 2 for x in scores]) / n
    std_dev = math.sqrt(variance)
    return mean, std_dev

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_full_path = os.path.join(script_dir, BASE_DIR)

    if not os.path.exists(base_full_path):
        print(f"Directory {base_full_path} not found.")
        return

    model_dirs = sorted([d for d in os.listdir(base_full_path) if os.path.isdir(os.path.join(base_full_path, d))])
    
    results_table = []

    for model_name in model_dirs:
        # Construct path to PSM result
        search_path = os.path.join(base_full_path, model_name, "eval_workspace", "psm_llm", "psm_llm_batch_result_*.json")
        files = glob(search_path)
        
        if not files:
             # Try fallback path just in case
            search_path = os.path.join(base_full_path, model_name, "eval_workspace", "psm_llm", "psm_llm_result_*.json")
            files = glob(search_path)
        
        if not files:
            # print(f"No PSM results found for {model_name}")
            continue
            
        all_entries = []
        for fpath in files:
            try:
                with open(fpath, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        all_entries.extend(data)
            except Exception as e:
                print(f"Error reading {fpath}: {e}")

        if not all_entries:
            print(f"Empty results for {model_name}")
            continue

        # Extract Overall Scores
        overall_scores = [entry.get("average_score", 0) for entry in all_entries]
        
        # Extract Dimension Scores
        dim_scores_map = {}
        for entry in all_entries:
            dims = entry.get("dimension_scores", {})
            for dim_name, dim_data in dims.items():
                score = 0
                if isinstance(dim_data, dict):
                    score = dim_data.get("score", 0)
                elif isinstance(dim_data, (int, float)):
                    score = dim_data
                
                if dim_name not in dim_scores_map:
                    dim_scores_map[dim_name] = []
                dim_scores_map[dim_name].append(score)

        # Calculate Stats
        mean_overall, std_overall = calculate_stats(overall_scores)
        
        model_result = {
            "Model": model_name,
            "Count": len(all_entries),
            "Overall Mean": mean_overall,
            "Overall Std": std_overall
        }
        
        for dim, scores in dim_scores_map.items():
            mean, std = calculate_stats(scores)
            model_result[f"{dim} Mean"] = mean
            model_result[f"{dim} Std"] = std
            
        results_table.append(model_result)

    if not results_table:
        print("No PSM data found in any output folder.")
        return

    # Print Overall Summary
    print("\n=== PSM Overall Statistics ===")
    print(f"{'Model':<20} | {'Count':<6} | {'Mean':<8} | {'Std Dev':<8}")
    print("-" * 50)
    for res in results_table:
        print(f"{res['Model']:<20} | {res['Count']:<6} | {res['Overall Mean']:<8.2f} | {res['Overall Std']:<8.2f}")
        
    # Collect all dimensions
    all_dims = set()
    for res in results_table:
        for k in res:
            if k.endswith(" Std") and k != "Overall Std":
                all_dims.add(k.replace(" Std", ""))
    
    sorted_dims = sorted(list(all_dims))

    # Print Dimension Means
    print("\n=== PSM Dimension Means ===")
    header = f"{'Model':<20}"
    for dim in sorted_dims:
        header += f" | {dim[:7]:<7}"
    print(header)
    print("-" * len(header))
    
    for res in results_table:
        row = f"{res['Model']:<20}"
        for dim in sorted_dims:
            val = res.get(f"{dim} Mean", -1)
            if val == -1:
                 row += f" | {'N/A':<7}"
            else:
                 row += f" | {val:<7.2f}"
        print(row)

    # Print Dimension Std Devs
    print("\n=== PSM Dimension Standard Deviations ===")
    print(header)
    print("-" * len(header))
    
    for res in results_table:
        row = f"{res['Model']:<20}"
        for dim in sorted_dims:
            val = res.get(f"{dim} Std", -1)
            if val == -1:
                 row += f" | {'N/A':<7}"
            else:
                 row += f" | {val:<7.2f}"
        print(row)

if __name__ == "__main__":
    main()
