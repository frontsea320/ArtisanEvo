import os
import sys
import json
import shutil
from pathlib import Path
from typing import Dict, Any

# 将 T2I-CompBench 添加到 sys.path 以便导入其模块（如果需要），
# 尽管我们主要通过 subprocess 运行它（根据其设计）。
from config import T2I_COMPBENCH_PATH, MOCK_MODE, USE_BATCH_EVAL

class Evaluator:
    def __init__(self, t2i_path: str, dataset_path: str = None, work_dir: str = None):
        self.t2i_path = Path(t2i_path)
        self.dataset_path = dataset_path
        self.eval_script = self.t2i_path / "eval_all.py"
        self.work_dir = Path(work_dir) if work_dir else (self.t2i_path / "examples")
        self.examples_dir = self.work_dir
        self.samples_dir = self.work_dir / "samples"
        
        # 确保目录存在
        self.samples_dir.mkdir(parents=True, exist_ok=True)

    def prepare_samples(self, image_paths: Dict[int, str]):
        """
        清除之前的样本并将新样本复制到 T2I-CompBench/examples/samples。
        T2I-CompBench 期望图像位于特定文件夹中，或者根据指标位于 samples 中。
        为简单起见，我们将它们放在 samples 根目录下。
        
        image_paths: 映射 index -> file_path 的字典
        """
        # 清除现有样本
        for item in self.samples_dir.iterdir():
            if item.is_file():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item)
        
        # [FIX] 清除 labels 目录以防止 3D 评估使用旧的深度图导致 FileNotFoundError
        labels_dir = self.examples_dir / "labels"
        if labels_dir.exists():
            shutil.rmtree(labels_dir)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        # 复制新图像
        for idx, path in image_paths.items():
            if path and os.path.exists(path):
                shutil.copy(path, self.samples_dir / Path(path).name)

    def evaluate(self) -> Dict[str, Any]:
        """
        运行 eval_all.py 并读取结果。
        """
        if MOCK_MODE:
            print("Mock Mode: Skipping actual T2I-CompBench evaluation.")
            return {"mock_metric": 0.8}

        import subprocess
        
        print("Running T2I-CompBench evaluation...")
        
        # 我们作为子进程运行 eval_all.py
        # 注意：eval_all.py 假设它从自己的目录运行或处理相对于自身的路径。
        # 根据我对 eval_all.py 的阅读，它使用 __file__ 来解析路径，所以应该没问题。
        
        cmd = [sys.executable, str(self.eval_script)]
        if self.dataset_path:
             cmd.extend(["--dataset_file", str(self.dataset_path)])
        cmd.extend(["--work_dir", str(self.work_dir)])
        cmd.extend(["--result_path", str(self.work_dir / "final_eval_results.json")])
        
        if USE_BATCH_EVAL:
            cmd.append("--batch")
        
        from config import SPATIAL_COMPLEX
        env = os.environ.copy()
        env["SPATIAL_COMPLEX"] = str(SPATIAL_COMPLEX)
        
        try:
            # 运行评估
            subprocess.run(cmd, cwd=str(self.t2i_path), check=True, env=env)
            
            # 读取结果
            result_path = self.work_dir / "final_eval_results.json"
            if result_path.exists():
                with open(result_path, "r") as f:
                    return json.load(f)
            else:
                print("Error: final_eval_results.json not found.")
                return {}
                
        except subprocess.CalledProcessError as e:
            print(f"Evaluation failed: {e}")
            return {}

    def parse_detailed_metrics(self, eval_results: Dict[str, Any]) -> Dict[int, Dict[str, float]]:
        """
        解析评估结果，返回每个个体的详细指标。
        返回: {individual_id: {'VQA': 0.8, '2D_Spatial': 0.5, ...}}
        """
        detailed_metrics = {}
        
        # 定义我们需要提取的指标键
        metric_keys = ["VQA", "2D_Spatial", "3D_Spatial", "CLIP_Similarity", "Numeracy", "PSM-LLM"]
        
        for key in metric_keys:
            if key in eval_results and isinstance(eval_results[key], list):
                for item in eval_results[key]:
                    # 假设 item 结构为 {'question_id': 123, 'answer': 0.8} 
                    # 或者 GPT-5 的 {'question_id': 123, 'dimension_scores': {...}, 'average_score': 100}
                    
                    qid = None
                    if 'question_id' in item:
                        qid = int(item['question_id'])
                    
                    if qid is not None:
                        if qid not in detailed_metrics:
                            detailed_metrics[qid] = {}

                        # Handle GPT-5 detailed scores
                        if key == "PSM-LLM" and "dimension_scores" in item:
                            # Store average (for fitness calculation)
                            if "average_score" in item:
                                detailed_metrics[qid]["PSM-LLM"] = float(item["average_score"])
                            
                            # Store detailed breakdown (nested dict)
                            psm_breakdown = {}
                            dim_scores = item["dimension_scores"]
                            for dim_name, dim_data in dim_scores.items():
                                if isinstance(dim_data, dict):
                                    psm_breakdown[dim_name] = {
                                        "score": dim_data.get("score", 0),
                                        "explanation": dim_data.get("explanation", "")
                                    }
                            
                            detailed_metrics[qid]["PSM-LLM_breakdown"] = psm_breakdown
                        
                        # Handle standard metrics
                        elif 'answer' in item:
                            score = float(item['answer'])
                            detailed_metrics[qid][key] = score
        
        return detailed_metrics
