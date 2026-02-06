
import os
import glob
import json
import numpy as np
import matplotlib.pyplot as plt

def plot_operator_rings():
    # Define root directory
    root_dir = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/ArtisanEvo/output"
    
    # Pattern
    pattern = os.path.join(root_dir, "complexdata_part_*", "run_1", "prompt_*", "evolution_log.json")
    log_files = glob.glob(pattern)
    
    print(f"Found {len(log_files)} log files.")
    
    if len(log_files) == 0:
        return

    # Data collection
    stats = {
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
                continue
                
            # Track first appearance of each individual_id
            first_appearance = {}
            for idx, entry in enumerate(data):
                ind_id = entry.get('individual_id')
                if ind_id is not None and ind_id not in first_appearance:
                    first_appearance[ind_id] = idx
            
            fitness_values = [entry.get('fitness', -1.0) for entry in data]
            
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

            # Gen 1 Best (Indices 0-6: Init + Gen1 Cross/Mut)
            idx_gen1 = np.argmax(fitness_values[:7])
            stats["Gen1"][get_origin_op(idx_gen1)] += 1

            # Gen 2 Best (Indices 0-8: + Gen2 Cross/Mut)
            idx_gen2 = np.argmax(fitness_values[:9])
            stats["Gen2"][get_origin_op(idx_gen2)] += 1

            # Gen 3 Best (Indices 0-10: + Gen3 Cross/Mut)
            idx_gen3 = np.argmax(fitness_values[:11])
            stats["Gen3"][get_origin_op(idx_gen3)] += 1
            
            valid_count += 1
        except Exception as e:
            # print(f"Error processing {log_path}: {e}")
            continue

    print(f"Processed {valid_count} logs.")

    # Prepare Data for Plotting
    # Order: Initialization, Crossover, Mutation
    labels = ["Initialization", "Crossover", "Mutation"]
    colors = ["#fab1a0", "#55efc4", "#74b9ff"] # Light Red, Light Green, Light Blue
    
    def get_sizes(gen_key):
        return [stats[gen_key]["Initialization"], stats[gen_key]["Crossover"], stats[gen_key]["Mutation"]]

    sizes_gen1 = get_sizes("Gen1")
    sizes_gen2 = get_sizes("Gen2")
    sizes_gen3 = get_sizes("Gen3")
    
    # Print stats to terminal
    print("\n--- Operator Distribution Stats ---")
    
    total = sum(sizes_gen1) if sum(sizes_gen1) > 0 else 1
    print(f"Gen 1 (Inner): Init {sizes_gen1[0]} ({sizes_gen1[0]/total:.1%}), Cross {sizes_gen1[1]} ({sizes_gen1[1]/total:.1%}), Mut {sizes_gen1[2]} ({sizes_gen1[2]/total:.1%})")
    
    total = sum(sizes_gen2) if sum(sizes_gen2) > 0 else 1
    print(f"Gen 2 (Middle): Init {sizes_gen2[0]} ({sizes_gen2[0]/total:.1%}), Cross {sizes_gen2[1]} ({sizes_gen2[1]/total:.1%}), Mut {sizes_gen2[2]} ({sizes_gen2[2]/total:.1%})")

    total = sum(sizes_gen3) if sum(sizes_gen3) > 0 else 1
    print(f"Gen 3 (Outer): Init {sizes_gen3[0]} ({sizes_gen3[0]/total:.1%}), Cross {sizes_gen3[1]} ({sizes_gen3[1]/total:.1%}), Mut {sizes_gen3[2]} ({sizes_gen3[2]/total:.1%})")

    
    # Plotting
    # Wider figure to fit legend on the right
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('equal')
    
    # Ring Settings
    # Inner (Gen 1) -> Middle (Gen 2) -> Outer (Gen 3)
    # Variable Widths: 0.2, 0.3, 0.4
    
    # Gradient Colors
    # Inner (Gen1), Middle (Gen2), Outer (Gen3)
    # Order: Init (Red-ish), Cross (Green-ish), Mut (Blue-ish)
    
    # Init: #fab1a0 (Original) -> Darken/Lighten
    # Cross: #55efc4 (Original)
    # Mut: #74b9ff (Original)
    
    # Inner (Lightest)
    colors_gen1 = ["#FFC4DA", "#E5F6FF", "#DDFFE0"] 
    # Middle (Medium)
    colors_gen2 = ["#FFD6E4", "#CEEEFF", "#C6FFC7"]
    # Outer (Darkest/Strongest)
    colors_gen3 = ["#FFEAF1", "#B7EAFF", "#B1FFAF"]
    
    # Outer: Gen 3
    ax.pie(sizes_gen3, radius=1.4, colors=colors_gen3, 
           wedgeprops=dict(width=0.4, edgecolor='w', linewidth=4), 
           labels=None, startangle=90)
    
    # Middle: Gen 2
    ax.pie(sizes_gen2, radius=1.0, colors=colors_gen2, 
           wedgeprops=dict(width=0.3, edgecolor='w', linewidth=4), 
           labels=None, startangle=90)
           
    # Inner: Gen 1
    ax.pie(sizes_gen1, radius=0.7, colors=colors_gen1, 
           wedgeprops=dict(width=0.2, edgecolor='w', linewidth=4), 
           labels=None, startangle=90)
    
    # Remove Legend and Annotations as requested
    # plt.legend(...) 
    
    # Custom Legend
    from matplotlib.patches import Patch
    
    # Calculate percentages for label text
    # Init
    pi1 = sizes_gen1[0]/sum(sizes_gen1) if sum(sizes_gen1) > 0 else 0
    pi2 = sizes_gen2[0]/sum(sizes_gen2) if sum(sizes_gen2) > 0 else 0
    pi3 = sizes_gen3[0]/sum(sizes_gen3) if sum(sizes_gen3) > 0 else 0
    label_init = f"Initialization: {pi1:.1%} $\\to$ {pi2:.1%} $\\to$ {pi3:.1%}"
    
    # Crossover
    pc1 = sizes_gen1[1]/sum(sizes_gen1) if sum(sizes_gen1) > 0 else 0
    pc2 = sizes_gen2[1]/sum(sizes_gen2) if sum(sizes_gen2) > 0 else 0
    pc3 = sizes_gen3[1]/sum(sizes_gen3) if sum(sizes_gen3) > 0 else 0
    label_cross = f"Crossover: {pc1:.1%} $\\to$ {pc2:.1%} $\\to$ {pc3:.1%}"
    
    # Mutation
    pm1 = sizes_gen1[2]/sum(sizes_gen1) if sum(sizes_gen1) > 0 else 0
    pm2 = sizes_gen2[2]/sum(sizes_gen2) if sum(sizes_gen2) > 0 else 0
    pm3 = sizes_gen3[2]/sum(sizes_gen3) if sum(sizes_gen3) > 0 else 0
    label_mut = f"Mutation: {pm1:.1%} $\\to$ {pm2:.1%} $\\to$ {pm3:.1%}"

    legend_elements = [
        # Init uses Gen1 color
        Patch(facecolor=colors_gen1[0], edgecolor='none', label=label_init),
        # Crossover uses Gen3 color
        Patch(facecolor=colors_gen3[1], edgecolor='none', label=label_cross),
        # Mutation uses Gen3 color
        Patch(facecolor=colors_gen3[2], edgecolor='none', label=label_mut)
    ]

    # Adjusted legend location for wider figure
    ax.legend(handles=legend_elements, loc='lower left', bbox_to_anchor=(0.95, 0.05), 
              fontsize=18, title_fontsize=18, frameon=False)

    output_path = os.path.join(root_dir, "operator_distribution_rings.png")
    plt.savefig(output_path, bbox_inches='tight', dpi=400)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    plot_operator_rings()
