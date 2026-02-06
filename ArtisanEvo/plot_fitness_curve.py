
import os
import glob
import json
import numpy as np
import matplotlib.pyplot as plt

def analyze_and_plot():
    # Define root directory
    root_dir = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/ArtisanEvo/output"
    
    # 1. Collect all log files
    # Pattern: complexdata_part_*/run_1/prompt_*/evolution_log.json
    pattern = os.path.join(root_dir, "complexdata_part_*", "run_1", "prompt_*", "evolution_log.json")
    log_files = glob.glob(pattern)
    
    print(f"Found {len(log_files)} log files.")
    
    if len(log_files) == 0:
        print("No log files found. Please check directory structure.")
        return

    # 2. Extract fitness data
    # We expect 11 points per log file: 5 init + 6 generation steps
    all_fitness = []  # List of lists, where each inner list has length 11
    
    valid_count = 0
    for log_path in log_files:
        try:
            with open(log_path, 'r') as f:
                data = json.load(f)
                
            if len(data) != 11:
                # print(f"Skipping {log_path}: Unexpected length {len(data)}")
                continue
                
            fitness_values = [entry.get('fitness', 0.0) for entry in data]
            all_fitness.append(fitness_values)
            valid_count += 1
            
        except Exception as e:
            print(f"Error reading {log_path}: {e}")
            
    print(f"Processed {valid_count} valid log files.")
    
    if valid_count == 0:
        print("No valid data collected.")
        return

    # 3. Compute Means
    # Convert to numpy array for easy mean computation along axis 0
    all_fitness_np = np.array(all_fitness)
    mean_fitness = np.mean(all_fitness_np, axis=0)
    
    print("Mean Fitness per point:", mean_fitness)

    # 4. Plotting
    from scipy.interpolate import interp1d
    
    plt.figure(figsize=(10, 6))
    
    # X-axis: 1 to 11
    x = np.array(range(1, 12))
    y = mean_fitness
    
    from scipy.interpolate import CubicSpline

    # Cubic Spline Interpolation (Passes through every point)
    # 1. Create dense x-axis
    x_new = np.linspace(x.min(), x.max(), 300)
    
    # 2. Fit cubic spline and evaluate
    cs = CubicSpline(x, y)
    y_smooth = cs(x_new)
    
    # Plot smooth curve
    # Points
    plt.scatter(x, y, color='#FFA528', zorder=5)
    # Line
    plt.plot(x_new, y_smooth, linestyle='-', color='#FFA528', zorder=5)
    
    # Y-axis limits
    plt.ylim(0.20, 0.25)
    
    # # Background colors for stages
    # # Part 1: Init (Points 1-5, extending to 5.5 boundary)
    # plt.axvspan(1, 5.5, color='#FBE6E6', alpha=1, lw=0)
    # # Part 2: Gen 1 (5.5 to 7.5)
    # plt.axvspan(5.5, 7.5, color='#EAF3EA', alpha=1, lw=0)
    # # Part 3: Gen 2 (7.5 to 9.5)
    # plt.axvspan(7.5, 9.5, color='#ECF3FD', alpha=1, lw=0)
    # # Part 4: Gen 3 (9.5 to 11)
    # plt.axvspan(9.5, 11, color='#E1D5E7', alpha=0.6, lw=0)
    
    # Labels
    # plt.title("Fitness Evolution Curve") # Removed title
    plt.xlabel("Evolution Step", fontsize=14, labelpad=15)
    plt.ylabel("Average Fitness Score", fontsize=14, labelpad=15)
    plt.xticks(x, fontsize=12)
    plt.yticks(fontsize=12)
    
    # Remove spines (borders)
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    
    # Grid
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5)
    
    # Manually add the top grid line at 0.25 because the top spine is hidden
    ax.axhline(0.25, color='gray', linestyle='--', linewidth=0.25, alpha=0.5)
    
    # Remove legend
    # plt.legend() 
    
    output_path = os.path.join(root_dir, "fitness_evolution_curve.png")
    plt.savefig(output_path, bbox_inches='tight', dpi=400)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    analyze_and_plot()
