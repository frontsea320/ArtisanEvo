import os
import json
import glob
import statistics

def extract_metrics():
    base_dir = "output"
    # Matches complexdata_part_00 to complexdata_part_09 and potentially others if user implied 0x hex? 
    # User said "complexdata+part_0x". "part_0x" usually means part_00..09? Or hex?
    # Given the ls output, it's 00..09. I'll use glob "complexdata_part_0*"
    
    search_pattern = os.path.join(base_dir, "complexdata_part_0*", "run_*", "prompt_*", "evolution_log.json")
    files = glob.glob(search_pattern)
    
    print(f"Found {len(files)} log files.")
    
    metrics_acc = {
        "VQA": [],
        "PSM-LLM": [],
        "PSM_breakdown": {}
    }
    
    processed_count = 0
    
    for f_path in files:
        try:
            with open(f_path, 'r') as f:
                data = json.load(f)
                
            # Filter for Generation 1 and Source = crossover_optimized
            # Note: Generation is 1-based in log.
            candidates = [
                x for x in data 
                if x.get('generation') == 1 #and x.get('source') == 'crossover_optimized'
            ]
            
            if not candidates:
                # Fallback: maybe source name is different?
                # Based on grep, it's 'crossover_optimized'.
                continue
                
            # Find lowest fitness
            # If fitness is missing, treat as infinity (ignore) or 0? 
            # Usually fitness is float.
            target = max(candidates, key=lambda x: x.get('fitness', float('inf')))
            
            # Extract metrics
            metrics = target.get('metrics', {})
            
            vqa = metrics.get('VQA')
            psm = metrics.get('PSM-LLM')
            breakdown = metrics.get('PSM-LLM_breakdown', {})
            
            if vqa is not None:
                metrics_acc['VQA'].append(vqa)
            if psm is not None:
                metrics_acc['PSM-LLM'].append(psm)
                
            for k, v in breakdown.items():
                if isinstance(v, dict) and 'score' in v:
                    score = v['score']
                    metrics_acc['PSM_breakdown'].setdefault(k, []).append(score)
            
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {f_path}: {e}")
            
    print(f"Processed {processed_count} logs with valid entries.")
    
    if processed_count == 0:
        print("No valid data found.")
        return

    print("-" * 30)
    print("Results (Means):")
    
    if metrics_acc['VQA']:
        print(f"VQA: {statistics.mean(metrics_acc['VQA']):.4f}")
    
    if metrics_acc['PSM-LLM']:
        print(f"PSM-LLM Mean: {statistics.mean(metrics_acc['PSM-LLM']):.4f}")
        print(f"PSM-LLM Std: {statistics.stdev(metrics_acc['PSM-LLM']):.4f}")
        
    print("\nPSM-LLM Breakdown Means:")
    for k, scores in metrics_acc['PSM_breakdown'].items():
        if scores:
            print(f"  {k}: {statistics.mean(scores):.4f}")
            
if __name__ == "__main__":
    extract_metrics()
