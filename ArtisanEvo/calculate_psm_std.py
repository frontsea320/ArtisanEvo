import os
import json
import math

SUMMARY_FILE = "output/final_aggregated_summary.json"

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
    output_dir = os.path.join(script_dir, "output")

    if not os.path.exists(output_dir):
        print(f"Directory {output_dir} not found.")
        return

    # Extract Scores
    overall_scores = []
    dim_scores_map = {}
    
    # Iterate over all parts
    processed_count = 0
    
    # Look for complexdata_part_00 to 09
    for i in range(10):
        part_name = f"complexdata_part_{i:02d}"
        part_dir = os.path.join(output_dir, part_name)
        
        if not os.path.exists(part_dir):
            # print(f"Skipping {part_name}: Directory not found.")
            continue
            
        # Find the run directory
        run_dirs = [d for d in os.listdir(part_dir) if d.startswith("run_") and os.path.isdir(os.path.join(part_dir, d))]
        run_dirs.sort() 
        
        if not run_dirs:
            # print(f"Skipping {part_name}: No run directories found.")
            continue
            
        target_run = run_dirs[-1] 
        run_path = os.path.join(part_dir, target_run)
        
        # Iterate over prompt directories
        prompt_dirs = [d for d in os.listdir(run_path) if d.startswith("prompt_") and os.path.isdir(os.path.join(run_path, d))]
        
        for p_dir in prompt_dirs:
            log_path = os.path.join(run_path, p_dir, "evolution_log.json")
            
            if not os.path.exists(log_path):
                continue
                
            try:
                with open(log_path, 'r') as f:
                    log_data = json.load(f)
            except Exception:
                continue
                
            if not isinstance(log_data, list) or not log_data:
                continue
                
            # Find Best Individual based on fitness
            best_ind = None
            max_fitness = -1.0
            
            for ind in log_data:
                if not isinstance(ind, dict): continue
                # specific metrics check
                metrics = ind.get("metrics", {})
                if not metrics: continue
                
                # Use fitness if available, otherwise assume last is best? or explicit check
                # Verify fitness key exists
                fit = ind.get("fitness", -1.0)
                if fit > max_fitness:
                    max_fitness = fit
                    best_ind = ind
            
            if not best_ind:
                continue

            metrics = best_ind.get("metrics", {})
            processed_count += 1
            
            # Overall Score
            psm_score = metrics.get("PSM-LLM")
            if psm_score is not None and isinstance(psm_score, (int, float)):
                 overall_scores.append(psm_score)
            
            # Breakdown
            breakdown = metrics.get("PSM-LLM_breakdown", {})
            if not breakdown:
                continue
                
            for dim_name, dim_data in breakdown.items():
                score = 0
                if isinstance(dim_data, dict):
                    score = dim_data.get("score", 0)
                elif isinstance(dim_data, (int, float)):
                    score = dim_data
                
                if dim_name not in dim_scores_map:
                    dim_scores_map[dim_name] = []
                dim_scores_map[dim_name].append(score)

    if processed_count == 0:
        print("No processed items found across all parts.")
        return

    # Calculate Stats
    mean_overall, std_overall = calculate_stats(overall_scores)
    
    # Prepare Result
    model_name = "ArtisanEvo"
    results_table = [{
        "Model": model_name,
        "Count": len(overall_scores),
        "Overall Mean": mean_overall,
        "Overall Std": std_overall
    }]
    
    for dim, scores in dim_scores_map.items():
        mean, std = calculate_stats(scores)
        results_table[0][f"{dim} Mean"] = mean
        results_table[0][f"{dim} Std"] = std

    # Output Tables
    # 1. Overall
    print("\n=== PSM Overall Statistics ===")
    print(f"{'Model':<20} | {'Count':<6} | {'Mean':<8} | {'Std Dev':<8}")
    print("-" * 50)
    for res in results_table:
        print(f"{res['Model']:<20} | {res['Count']:<6} | {res['Overall Mean']:<8.2f} | {res['Overall Std']:<8.2f}")

    # 2. Dimension Means
    # Collect dimensions
    all_dims = set()
    for res in results_table:
        for k in res:
            if k.endswith(" Std") and k != "Overall Std":
                all_dims.add(k.replace(" Std", ""))
    
    sorted_dims = sorted(list(all_dims))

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

    # 3. Dimension Std Devs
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
