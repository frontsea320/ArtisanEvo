import os
import sys
import json
import shutil
import argparse
import subprocess
import glob
from pathlib import Path
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description="Evaluate generated images using ArtisanEvo metrics.")
    parser.add_argument("--image_dir", type=str, default="outputs/gpt-image-1-mini", help="Directory containing generated images")
    parser.add_argument("--dataset", type=str, default="../dataset/Structured Semantic Prompt.json", help="Path to original dataset JSON")
    parser.add_argument("--batch", action="store_true", help="Use Batch PSM-LLM evaluation")
    args = parser.parse_args()

    # Paths
    script_dir = Path(__file__).parent.absolute()
    
    # Resolve image_dir relative to script if not absolute
    image_dir = Path(args.image_dir)
    if not image_dir.is_absolute():
        image_dir = script_dir / image_dir
        
    if not image_dir.exists():
        print(f"Error: Image directory {image_dir} does not exist.")
        return

    # Resolve dataset path
    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = script_dir / dataset_path
        
    if not dataset_path.exists():
        print(f"Error: Dataset {dataset_path} does not exist.")
        return

    # Load existing results for incremental evaluation
    detailed_out_path = image_dir / "evaluation_results.json"
    existing_results = {}
    completed_ids = set()

    if detailed_out_path.exists():
        print(f"Loading existing results from {detailed_out_path}...")
        try:
            with open(detailed_out_path, "r") as f:
                content = f.read()
                if content.strip():
                    existing_results = json.loads(content)
                    # Convert keys to int if possible (since json keys are always strings)
                    existing_results = {int(k) if k.isdigit() else k: v for k, v in existing_results.items()}
                    
                    # Identify items that have PSM-LLM evaluated
                    for qid, metrics in existing_results.items():
                        if "PSM-LLM" in metrics:
                            completed_ids.add(qid)
                    print(f"Found {len(completed_ids)} images with existing PSM-LLM results.")
        except Exception as e:
            print(f"Warning: Failed to load existing results: {e}")

    # Create temporary work directory for evaluation
    work_dir = image_dir / "eval_workspace"
    samples_dir = work_dir / "samples"
    
    # Clean/Create work dir - BUT DO NOT DELETE if we want incremental (actually we just need to ensure Empty unless we want to keep previous run's files?)
    # Since we filter what we copy, we should clear the samples dir to ensure eval_all.py only sees what we want it to see.
    if work_dir.exists():
        # shutil.rmtree(work_dir) # Don't remove the whole workspace used by other processes potentially
        if samples_dir.exists():
            shutil.rmtree(samples_dir)
    
    work_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy images to samples path (Skipping completed ones)
    print(f"Copying images from {image_dir} to {samples_dir}...")
    image_files = glob.glob(str(image_dir / "*.png")) + glob.glob(str(image_dir / "*.jpg"))
    
    if not image_files:
        print("No images found to evaluate.")
        return

    images_to_evaluate = []
    skipped_count = 0

    for img_path in tqdm(image_files):
        # Extract ID from filename to check against completed_ids
        # Assuming filename format like: prompt_id.png or similar ending in _id.ext
        try:
            fname = Path(img_path).name
            base_name = os.path.splitext(fname)[0]
            # Try to grab the last part as ID
            id_part = base_name.split("_")[-1]
            if id_part.isdigit():
                qid = int(id_part)
            else:
                qid = id_part # Use string ID if not int
                
            if qid in completed_ids:
                skipped_count += 1
                continue
        except Exception:
            # If we can't parse ID, force re-eval/copy
            pass
            
        shutil.copy(img_path, samples_dir / Path(img_path).name)
        images_to_evaluate.append(img_path)

    print(f"Copied {len(images_to_evaluate)} images for evaluation. Skipped {skipped_count} already evaluated.")

    if not images_to_evaluate:
        print("All images have been already evaluated (PSM-LLM). Skipping T2I-CompBench run.")
        # We still proceed to saving matching the exit format, ensuring updated averages if needed
        # We simulate raw_results as empty since we rely on existing_results
        new_detailed_metrics = {}
    else:
        # Locate eval_all.py
        repo_root = script_dir.parent
        t2i_path = repo_root / "T2I-CompBench-main"
        eval_script = t2i_path / "eval_all.py"
        
        if not eval_script.exists():
            print(f"Error: Evaluation script not found at {eval_script}")
            return

        print("Running T2I-CompBench evaluation...")
        
        # Construct command
        python_exe = sys.executable
        final_result_json = work_dir / "final_eval_results.json"
        
        # Remove previous result file to avoid confusion
        if final_result_json.exists():
            os.remove(final_result_json)

        cmd = [
            python_exe, str(eval_script),
            "--dataset_file", str(dataset_path),
            "--work_dir", str(work_dir),
            "--result_path", str(final_result_json)
        ]
        
        if args.batch:
            cmd.append("--batch")
        
        env = os.environ.copy()
        env["SPATIAL_COMPLEX"] = "True"
        
        try:
            subprocess.run(cmd, cwd=str(t2i_path), check=True, env=env)
        except subprocess.CalledProcessError as e:
            print(f"Evaluation failed with exit code {e.returncode}")
            return

        # Parse new results
        if not final_result_json.exists():
            print("Error: Evaluation produced no results file.")
            return # Or proceed if we want to just save old stuff
            
        with open(final_result_json, "r") as f:
            raw_results = json.load(f)
            
        print("Parsing detailed new results...")
        new_detailed_metrics = {}
        metric_keys = ["VQA", "2D_Spatial", "3D_Spatial", "CLIP_Similarity", "Numeracy", "PSM-LLM"]
        
        for key in metric_keys:
            if key in raw_results and isinstance(raw_results[key], list):
                for item in raw_results[key]:
                    qid = None
                    if 'question_id' in item:
                        # Try to cast to int if it looks like int
                        try:
                            qid = int(item['question_id'])
                        except:
                            qid = item['question_id']
                    
                    if qid is not None:
                        if qid not in new_detailed_metrics:
                            new_detailed_metrics[qid] = {}

                        # Handle PSM-LLM
                        if key == "PSM-LLM":
                                if "average_score" in item:
                                    new_detailed_metrics[qid]["PSM-LLM"] = float(item["average_score"])
                        else:
                            if 'answer' in item:
                                try:
                                    score = float(item['answer'])
                                    new_detailed_metrics[qid][key] = score
                                except (ValueError, TypeError):
                                    pass

    # Merge Logic: Start with existing results, update with new results
    # Use existing_results as base
    final_metrics = existing_results.copy()
    
    # Update with new runs (this handles re-runs or new images)
    for qid, metrics in new_detailed_metrics.items():
        if qid not in final_metrics:
            final_metrics[qid] = {}
        final_metrics[qid].update(metrics)

    # Calculate averages
    metric_keys = ["VQA", "2D_Spatial", "3D_Spatial", "CLIP_Similarity", "Numeracy", "PSM-LLM"]
    sums = {k: 0.0 for k in metric_keys}
    counts = {k: 0 for k in metric_keys}
    
    for qid, metrics in final_metrics.items():
        for k, v in metrics.items():
            if k in sums:
                sums[k] += v
                counts[k] += 1
                
    averages = {}
    for k in metric_keys:
        if counts[k] > 0:
            averages[k] = sums[k] / counts[k]
        else:
            averages[k] = 0.0
            
    # Save outputs
    avg_out_path = image_dir / "average_results.json"
    
    with open(detailed_out_path, "w") as f:
        json.dump(final_metrics, f, indent=4)
        
    with open(avg_out_path, "w") as f:
        json.dump(averages, f, indent=4)
        
    print(f"Detailed results saved to: {detailed_out_path} (Merged {len(final_metrics)} items)")
    print(f"Average results saved to: {avg_out_path}")
    print("Averages:")
    print(json.dumps(averages, indent=4))
    
    # Cleanup copied samples
    if samples_dir.exists():
        print(f"Cleaning up copied samples from {samples_dir}...")
        shutil.rmtree(samples_dir)

    # Cleanup workspace if desired (optional)
    # shutil.rmtree(work_dir)

if __name__ == "__main__":
    main()
