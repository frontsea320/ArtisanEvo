
import os
import glob
import json
import numpy as np

def analyze_operator_distribution():
    # Define root directory
    root_dir = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/ArtisanEvo/output"
    
    # Pattern: complexdata_part_*/run_1/prompt_*/evolution_log.json
    pattern = os.path.join(root_dir, "complexdata_part_*", "run_1", "prompt_*", "evolution_log.json")
    log_files = glob.glob(pattern)
    
    print(f"Found {len(log_files)} log files.")
    
    if len(log_files) == 0:
        print("No log files found.")
        return

    # Counters
    stats = {
        "Global": {"Initialization": 0, "Crossover": 0, "Mutation": 0},
        "Gen1": {"Initialization": 0, "Crossover": 0, "Mutation": 0},
        "Gen2": {"Initialization": 0, "Crossover": 0, "Mutation": 0},
        "Gen3": {"Initialization": 0, "Crossover": 0, "Mutation": 0}
    }
    
    valid_count = 0
    for log_path in log_files:
        try:
            with open(log_path, 'r') as f:
                data = json.load(f)
                
            if len(data) != 11:
                # print(f"Skipping {log_path}: Unexpected length {len(data)}")
                continue
                
            # Find index of max fitness
            fitness_values = [entry.get('fitness', -1.0) for entry in data]
            
            # Track first appearance of each individual_id
            first_appearance = {}
            for idx, entry in enumerate(data):
                ind_id = entry.get('individual_id')
                if ind_id is not None and ind_id not in first_appearance:
                    first_appearance[ind_id] = idx
            

            def get_op(idx):
                if 0 <= idx <= 4: return "Initialization"
                if idx in [5, 7, 9]: return "Crossover"
                if idx in [6, 8, 10]: return "Mutation"
                return "Unknown"

            def get_origin_op(best_idx_in_range):
                # Find the ID of the best individual in this range
                best_entry = data[best_idx_in_range]
                best_id = best_entry.get('individual_id')
                
                # Find where this ID *first* appeared
                origin_idx = first_appearance.get(best_id, best_idx_in_range)
                
                return get_op(origin_idx)

            # Global Best
            idx_global = np.argmax(fitness_values)
            stats["Global"][get_origin_op(idx_global)] += 1

            # Gen 1 Best
            idx_gen1 = np.argmax(fitness_values[:7])
            stats["Gen1"][get_origin_op(idx_gen1)] += 1

            # Gen 2 Best
            idx_gen2 = np.argmax(fitness_values[:9])
            stats["Gen2"][get_origin_op(idx_gen2)] += 1

            # Gen 3 Best
            idx_gen3 = np.argmax(fitness_values[:11])
            stats["Gen3"][get_origin_op(idx_gen3)] += 1
            
            valid_count += 1
        except Exception as e:
            print(f"Error reading {log_path}: {e}")
            
    print(f"\nProcessed {valid_count} valid log files.")
    
    total = valid_count if valid_count > 0 else 1
    
    # Print function helper
    def print_dist(name, dist):
        print(f"\n--- {name} ---")
        for op, count in dist.items():
            percentage = (count / total) * 100
            print(f"{op}: {count} ({percentage:.2f}%)")

    print_dist("Generation 1 Best (Indices 0-6)", stats["Gen1"])
    print_dist("Generation 2 Best (Indices 0-8)", stats["Gen2"])
    print_dist("Generation 3 Best (Indices 0-10)", stats["Gen3"])

if __name__ == "__main__":
    analyze_operator_distribution()
