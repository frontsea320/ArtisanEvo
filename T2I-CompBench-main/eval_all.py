import os
import sys
import json
import subprocess
from pathlib import Path

# Root paths
ROOT = Path(__file__).absolute().parent
EXAMPLES = None
SAMPLES = None
LABELS = None

def configure_paths(work_dir: str):
    global EXAMPLES, SAMPLES, LABELS
    EXAMPLES = Path(work_dir).resolve()
    SAMPLES = EXAMPLES / "samples"
    LABELS = EXAMPLES / "labels"
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    LABELS.mkdir(parents=True, exist_ok=True)

# ===== Helper =====
def run_cmd(cmd: str, cwd: Path = ROOT):
    """
    在指定目录(cwd)下执行命令。
    """
    print(f"\n\n===== Running: {cmd} (in {cwd}) =====\n")
    # shell=True 允许我们使用 cd 命令 (虽然 subprocess.run 的 cwd 参数更好)
    # 这里为了兼容性，直接使用 cwd 参数控制工作目录
    status = subprocess.run(cmd, shell=True, cwd=str(cwd))
    if status.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")

def ensure_dirs():
    (LABELS / "depth").mkdir(parents=True, exist_ok=True)
    (LABELS / "depth" / "samples").mkdir(parents=True, exist_ok=True)

def fix_depth_structure():
    """Fix wrong depth map directory from 3D evaluator (move depth/examples/samples -> depth/samples)."""
    wrong_dir = LABELS / "depth" / "examples" / "samples"
    correct_dir = LABELS / "depth" / "samples"

    if wrong_dir.exists():
        for f in wrong_dir.iterdir():
            f.rename(correct_dir / f.name)
        # remove the extra 'examples' directory
        os.system(f"rm -rf {LABELS / 'depth' / 'examples'}")
        print("✔ Fixed depth directory structure.")

# ===== Single metrics =====
def eval_vqa(results: dict, dataset_file: str):
    """BLIP-VQA (attribute binding)."""
    run_cmd(f"{sys.executable} BLIP_vqa.py --out_dir='{EXAMPLES}' --dataset_file='{dataset_file}'", cwd=ROOT / "BLIPvqa_eval")
    
    res_path = EXAMPLES / "annotation_blip" / "vqa_result.json"
    
    if res_path.exists():
        results["VQA"] = json.load(open(res_path))
    else:
        results["VQA"] = "No result produced."

def eval_2d_spatial(results: dict, dataset_file: str):
    """UniDet 2D spatial evaluation."""
    complex_flag = ""
    if os.getenv("SPATIAL_COMPLEX") == "True":
        complex_flag = " --complex True"
        
    run_cmd(f"{sys.executable} 2D_spatial_eval.py --outpath='{EXAMPLES}'{complex_flag} --dataset_file='{dataset_file}'", cwd=ROOT / "UniDet_eval")
    
    r = EXAMPLES / "labels" / "annotation_obj_detection_2d" / "vqa_result.json"
    if r.exists():
        results["2D_Spatial"] = json.load(open(r))
    else:
        results["2D_Spatial"] = "No results."

def eval_numeracy(results: dict, dataset_file: str):
    """UniDet numeracy evaluation."""
    run_cmd(f"{sys.executable} numeracy_eval.py --outpath='{EXAMPLES}' --dataset_file='{dataset_file}'", cwd=ROOT / "UniDet_eval")
    
    r = EXAMPLES / "annotation_num" / "vqa_result.json"
    if r.exists():
        results["Numeracy"] = json.load(open(r))
    else:
        results["Numeracy"] = "No results."

def eval_3d_spatial(results: dict, dataset_file: str):
    """UniDet 3D spatial evaluation (depth + detection)."""
    ensure_dirs()
    run_cmd(f"{sys.executable} 3D_spatial_eval.py --outpath='{EXAMPLES}' --dataset_file='{dataset_file}'", cwd=ROOT / "UniDet_eval")
    
    fix_depth_structure()
    r = EXAMPLES / "labels" / "annotation_obj_detection_3d" / "vqa_result.json"
    if r.exists():
        results["3D_Spatial"] = json.load(open(r))
    else:
        results["3D_Spatial"] = "No results."

def eval_clip_similarity(results: dict, dataset_file: str):
    """CLIPScore for non-spatial relationships."""
    complex_flag = ""
    if os.getenv("SPATIAL_COMPLEX") == "True":
        complex_flag = " --complex True"
        
    run_cmd(f"{sys.executable} CLIP_similarity.py --outpath='{EXAMPLES}'{complex_flag} --dataset_file='{dataset_file}'", cwd=ROOT / "CLIPScore_eval")
    
    r = EXAMPLES / "annotation_clip" / "vqa_result.json"
    if r.exists():
        results["CLIP_Similarity"] = json.load(open(r))
    else:
        results["CLIP_Similarity"] = "No results."

# ===== 3-in-1 (official combined metric) =====
def eval_three_in_one(results: dict, dataset_file: str):
    """Run official 3-in-1 evaluator (attribute + spatial combo)."""
    run_cmd(f"{sys.executable} 3_in_1.py --outpath='{EXAMPLES}' --dataset_file='{dataset_file}'", cwd=ROOT / "3_in_1_eval")
    
    r = EXAMPLES / "annotation_3_in_1" / "vqa_result.json"
    if r.exists():
        results["3_in_1"] = json.load(open(r))
    else:
        results["3_in_1"] = "No results."



def eval_psm_llm(results: dict, dataset_file: str):
    """Run PSM-LLM (Precision Semantic Match) evaluation."""
    cmd = (
        f'{sys.executable} PSM_LLM_eval.py '
        f'--start 0 --step 1 '
        f'--image_path "{EXAMPLES}" '
        f'--dataset_path "{dataset_file}"'
    )
    run_cmd(cmd, cwd=ROOT / "MLLM_eval")
    
    out_name = "psm_llm_result_0_1.json"
    r = EXAMPLES / "psm_llm" / out_name
    if r.exists():
        # Load the detailed results list
        results["PSM-LLM"] = json.load(open(r))
    else:
        results["PSM-LLM"] = "No results."

def eval_psm_llm_batch(results: dict, dataset_file: str):
    """Run Batch PSM-LLM (One-shot per image) evaluation."""
    cmd = (
        f'{sys.executable} PSM_LLM_batch_eval.py '
        f'--start 0 --step 1 '
        f'--image_path "{EXAMPLES}" '
        f'--dataset_path "{dataset_file}"'
    )
    run_cmd(cmd, cwd=ROOT / "MLLM_eval")
    
    out_name = "psm_llm_batch_result_0_1.json"
    r = EXAMPLES / "psm_llm" / out_name
    if r.exists():
        results["PSM-LLM"] = json.load(open(r))
    else:
        results["PSM-LLM"] = "No results (Batch failed)."

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_file", type=str, default="../../dataset/prompt_decompositions.json", help="Path to the dataset JSON file")
    parser.add_argument("--work_dir", type=str, default=None, help="Evaluation working directory (isolated per session)")
    parser.add_argument("--result_path", type=str, default=None, help="Path to write final results JSON")
    parser.add_argument("--batch", action="store_true", help="Use Batch PSM-LLM evaluation (faster but slightly less strict)")
    args = parser.parse_args()

    # Convert to absolute path to be safe when passed to subprocesses
    dataset_file = os.path.abspath(args.dataset_file)
    work_dir = args.work_dir if args.work_dir else (ROOT / "examples")
    configure_paths(work_dir)
    print(f"Using dataset file: {dataset_file}")
    print(f"Using work dir: {EXAMPLES}")

    results = {}

    print("🚀 Starting T2I-CompBench full evaluation...")

    # 1. 基础自动指标
    try:
        eval_vqa(results, dataset_file)
    except Exception as e:
        print(f"⚠️ VQA evaluation failed: {e}")

    try:
        eval_2d_spatial(results, dataset_file)
    except Exception as e:
        print(f"⚠️ 2D Spatial evaluation failed: {e}")

    try:
        eval_numeracy(results, dataset_file)
    except Exception as e:
        print(f"⚠️ Numeracy evaluation failed: {e}")

    try:
        eval_3d_spatial(results, dataset_file)
    except Exception as e:
        print(f"⚠️ 3D Spatial evaluation failed: {e}")

    try:
        eval_clip_similarity(results, dataset_file)
    except Exception as e:
        print(f"⚠️ CLIP evaluation failed: {e}")

    # 2. 官方 3-in-1 综合指标
    # try:
    #     eval_three_in_one(results, dataset_file)
    # except Exception as e:
    #     print(f"⚠️ 3-in-1 evaluation failed: {e}")

    # 3. 多模态大模型评测（GPT-4V / GPT-4o）
    # 默认不跑，除非配置了 API Key
    # 3. 多模态大模型评测（GPT-4V / GPT-4o）
    # [FIX] 由于 API Key 已硬编码在 gpt4v_eval.py 中，这里直接运行，不再检查环境变量
    # if os.getenv("OPENAI_API_KEY"):
    if True:
        try:
            if args.batch:
                print("⚡ Using Batch PSM-LLM Evaluation...")
                eval_psm_llm_batch(results, dataset_file)
            else:
                eval_psm_llm(results, dataset_file)
        except Exception as e:
            print(f"⚠️ MLLM (PSM-LLM) evaluation failed: {e}")
            results["PSM-LLM"] = f"Failed: {e}"
    # else:
    #     print("ℹ️ Skipping MLLM evaluation (OPENAI_API_KEY not set)")

    # 总结到一个 json 里
    summary_path = Path(args.result_path).resolve() if args.result_path else (EXAMPLES / "final_eval_results.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=4)

    print("\n\n🎉 ALL DONE! Results saved to:")
    print(summary_path)

if __name__ == "__main__":
    main()
