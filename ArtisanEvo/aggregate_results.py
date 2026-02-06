import os
import json
import glob
from pathlib import Path

def main():
    root_dir = Path(__file__).parent.absolute()
    output_dir = root_dir / "output"
    
    # Configuration
    parts = 10
    total_prompts = 0
    all_results = {}
    
    # We want to aggregate these metrics (and their PSM-LLM breakdown if possible, but let's stick to average first)
    # The metrics keys match what's in evolution_log "metrics" block
    metric_keys = ["VQA", "CLIP_Similarity", "2D_Spatial", "3D_Spatial", "Numeracy", "PSM-LLM"]
    
    print("Scanning output directories...")
    
    for i in range(parts):
        part_dir = output_dir / f"complexdata_part_{i:02d}"
        if not part_dir.exists():
            print(f"Warning: {part_dir} not found.")
            continue
            
        # Inside part dir, look for runs. Usually run_1? Or traverse all runs?
        # User prompt says "output里面十个子数据集", usually implies run_1 or latest run.
        # Let's assume run_1 for simplicity, or grab the only run folder if there's one.
        # Or better: check for any directory startswith "run_"
        run_dirs = sorted([d for d in part_dir.iterdir() if d.is_dir() and d.name.startswith("run_")])
        if not run_dirs:
            print(f"Warning: No run directories found in {part_dir}")
            continue
            
        # Use the first one or latest? Let's assume run_1 is standard based on context
        target_run_dir = run_dirs[0] 
        print(f"Processing {target_run_dir}...")
        
        # Traverse prompt directories
        prompt_dirs = sorted([d for d in target_run_dir.iterdir() if d.is_dir() and d.name.startswith("prompt_")])
        
        for p_dir in prompt_dirs:
            prompt_name = p_dir.name # e.g., prompt_0, prompt_93
            
            # 1. Try prompt_result.json
            res_file = p_dir / "prompt_result.json"
            best_metrics = None
            source = None
            
            if res_file.exists():
                try:
                    with open(res_file, "r") as f:
                        data = json.load(f)
                        # prompt_result.json usually contains the final best individual structure
                        if "metrics" in data:
                            best_metrics = data["metrics"]
                            source = "prompt_result"
                        elif isinstance(data, list) and len(data) > 0: # Sometimes it might be a list
                             if "metrics" in data[-1]:
                                 best_metrics = data[-1]["metrics"]
                                 source = "prompt_result (list)"
                except Exception as e:
                    print(f"Error reading {res_file}: {e}")

            # 2. Fallback to evolution_log.json
            if best_metrics is None:
                log_file = p_dir / "evolution_log.json"
                if log_file.exists():
                    try:
                        with open(log_file, "r") as f:
                            log_data = json.load(f)
                            
                        # Find entry with max fitness
                        if log_data and isinstance(log_data, list):
                            best_entry = max(log_data, key=lambda x: x.get("fitness", -float('inf')))
                            if "metrics" in best_entry:
                                best_metrics = best_entry["metrics"]
                                source = "evolution_log (max fitness)"
                    except Exception as e:
                        print(f"Error reading {log_file}: {e}")
            
            if best_metrics:
                unique_key = f"part_{i:02d}_{prompt_name}"
                all_results[unique_key] = {
                    "source": source,
                    "metrics": best_metrics
                }
            else:
                # print(f"Missing metrics for {prompt_name} in {target_run_dir.name}")
                pass

    print(f"\nCollected results for {len(all_results)} prompts.")
    
    # Compute Averages
    sums = {k: 0.0 for k in metric_keys}
    counts = {k: 0 for k in metric_keys}
    
    for pid, res in all_results.items():
        metrics = res["metrics"]
        for k in metric_keys:
            if k in metrics:
                try:
                    val = float(metrics[k])
                    sums[k] += val
                    counts[k] += 1
                except (ValueError, TypeError):
                    pass
                    
    averages = {}
    for k in metric_keys:
        if counts[k] > 0:
            averages[k] = sums[k] / counts[k]
        else:
            averages[k] = 0.0
            
    # Output
    print("\n" + "="*40)
    print("FINAL AGGREGATED METRICS")
    print("="*40)
    print(json.dumps(averages, indent=4))
    
    # Save to file
    final_out = output_dir / "final_aggregated_summary.json"
    with open(final_out, "w") as f:
        json.dump({
            "averages": averages,
            "detailed_results": all_results
        }, f, indent=4)
        
    print(f"\nDetailed results saved to {final_out}")

if __name__ == "__main__":
    main()
