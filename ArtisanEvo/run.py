import os
import json
import glob
from pathlib import Path
from manager import EvolutionManager
from config import OUTPUT_BASE_DIR

import argparse

def process_dataset(dataset_path: str, num_runs: int = 1):
    """
    处理单个数据集文件 (.txt)，运行 num_runs 次
    """
    dataset_name = Path(dataset_path).stem
    print(f"\n========== Processing Dataset: {dataset_name} (Runs: {num_runs}) ==========")
    
    # 读取 Prompt 列表
    if dataset_path.endswith('.json'):
        with open(dataset_path, 'r') as f:
            data = json.load(f)
            prompts = list(data.keys())
    else:
        with open(dataset_path, 'r') as f:
            prompts = [line.strip() for line in f if line.strip()]
    
    # 数据集根输出目录
    dataset_output_dir = os.path.join(OUTPUT_BASE_DIR, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)
    
    for run_id in range(1, num_runs + 1):
        print(f"\n----- Starting Run {run_id}/{num_runs} for {dataset_name} -----")
        
        # 为每次运行创建子目录: output/dataset_name/run_X
        run_output_dir = os.path.join(dataset_output_dir, f"run_{run_id}")
        os.makedirs(run_output_dir, exist_ok=True)
        
        summary_results = []
        
        for i, prompt in enumerate(prompts):
            print(f"\n>>> [Run {run_id}] Processing Prompt {i+1}/{len(prompts)}: {prompt}")
            
            # output/dataset_name/run_X/prompt_Y
            prompt_output_dir = os.path.join(run_output_dir, f"prompt_{i}")

            # [RESUME FEATURE] Check if this prompt has already been completed
            # We check for the existence of evolution_log.json which is the final artifact
            log_file = os.path.join(prompt_output_dir, "evolution_log.json")
            if os.path.exists(log_file):
                print(f"Skipping Prompt {i+1}: Already completed (Found {log_file}).")
                continue
            
            # [FIX] Pass dataset_path to manager so it can be propagated to evaluator
            manager = EvolutionManager(output_dir=prompt_output_dir, dataset_path=dataset_path)
            result = manager.run(prompt)
            
            summary_results.append({
                "prompt_id": i,
                "initial_prompt": prompt,
                "final_prompt": result["best_prompt"],
                "fitness": result["best_fitness"],
                "metrics": result["metrics"],
                "final_image_path": result["final_image_path"],
                "total_llm_tokens": result.get("total_llm_tokens", 0),
                "total_vlm_tokens": result.get("total_vlm_tokens", 0)
            })
            
        # 保存该次运行的汇总 JSON
        summary_file = os.path.join(run_output_dir, "summary.json")
        with open(summary_file, 'w') as f:
            json.dump(summary_results, f, indent=4)
        
        print(f"Run {run_id} complete. Summary saved to {summary_file}")

def main():
    parser = argparse.ArgumentParser(description="Batch process datasets for Prompt Evolution")
    parser.add_argument("--runs", type=int, default=1, help="Number of times to run each dataset")
    parser.add_argument("--dataset", type=str, help="Specific dataset file to run (e.g., mini_test.txt)")
    args = parser.parse_args()

    # 数据集目录 (根目录下的 dataset/)
    # 假设 run.py 在 ArtisanEvo/ 下，根目录是 ../
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    dataset_dir = os.path.join(root_dir, "dataset")
    
    if not os.path.exists(dataset_dir):
        print(f"Dataset directory not found: {dataset_dir}")
        return
    
    if args.dataset:
        target_file = os.path.join(dataset_dir, args.dataset)
        if not os.path.exists(target_file):
            print(f"Dataset file not found: {target_file}")
            return
        dataset_files = [target_file]
    else:
        # 查找所有 .txt 和 .json 文件
        dataset_files = glob.glob(os.path.join(dataset_dir, "*.txt")) + glob.glob(os.path.join(dataset_dir, "*.json"))
    
    if not dataset_files:
        print("No .txt or .json files found in dataset directory.")
        return
        
    for ds_file in dataset_files:
        process_dataset(ds_file, num_runs=args.runs)

if __name__ == "__main__":
    main()
