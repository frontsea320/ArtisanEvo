import time
import json
from typing import List, Dict, Any
from config import *
from llm.client import LLMClient
from llm.decomposer import PromptDecomposer, PromptGroup
from llm.reflector import Reflector
from llm.mutator import Mutator
from vlm.generator import ImageGenerator
from evaluation.evaluator import Evaluator
from evolution.operators import Crossover

class EvolutionManager:
    def __init__(self, output_dir: str = None, dataset_path: str = None):
        # 初始化客户端
        self.llm_client = LLMClient(LLM_API_KEY, LLM_BASE_URL, LLM_MODEL)
        
        # 设置输出目录
        if output_dir:
            self.output_dir = output_dir
        else:
            self.output_dir = OUTPUT_BASE_DIR
            
        self.evolution_images_dir = os.path.join(self.output_dir, "evolution_images")
        self.final_images_dir = os.path.join(self.output_dir, "final_images")
        self.log_file = os.path.join(self.output_dir, "evolution_log.json")
        self.reflection_file = os.path.join(self.output_dir, "reflection_history.json")
        self.dataset_path = dataset_path
        
        os.makedirs(self.evolution_images_dir, exist_ok=True)
        os.makedirs(self.final_images_dir, exist_ok=True)
        
        # 初始化模块
        self.decomposer = PromptDecomposer(self.llm_client)
        # Generator 需要知道输出目录，这里我们传入 evolution_images_dir
        self.generator = ImageGenerator(VLM_API_KEY, VLM_BASE_URL, VLM_MODEL, self.evolution_images_dir, api_type=LLM_API_TYPE, api_version=LLM_API_VERSION)
        eval_work_dir = os.path.join(self.output_dir, f"t2i_eval_{os.getpid()}")
        self.evaluator = Evaluator(T2I_COMPBENCH_PATH, dataset_path=self.dataset_path, work_dir=eval_work_dir)
        self.reflector = Reflector(self.llm_client)
        self.mutator = Mutator(self.llm_client)
        self.crossover = Crossover()
        
        self.population: List[Dict[str, Any]] = [] # 列表包含 {prompt_group, image_path, fitness, metrics}
        
        # Token 计数器
        self.total_llm_tokens = 0
        self.total_vlm_tokens = 0

    def _calculate_fitness(self, metrics: Dict[str, float]) -> float:
        """
        Calculate fitness from metrics.
        Normalize PSM-LLM (0-100) to 0-1 range to align with other metrics (0-1).
        """
        if not metrics:
            return 0.0
        
        normalized_scores = []
        for key, value in metrics.items():
            if not isinstance(value, (int, float)):
                continue
            
            # Normalize PSM-LLM (0-100) to 0-1
            if key == "PSM-LLM":
                normalized_scores.append(value / 100.0)
            else:
                normalized_scores.append(value)
        
        # Hardcoded to 6 metrics to penalize OOM/missing metrics
        # Metrics: VQA, 2D_Spatial, 3D_Spatial, CLIP_Similarity, Numeracy, PSM-LLM
        return sum(normalized_scores) / 6.0

    def run(self, initial_prompt: str):
        print(f"Starting evolution for prompt: {initial_prompt}")
        
        # 1. 初始化
        print("--- Initialization Phase ---")
        prompt_groups = self.decomposer.decompose(initial_prompt, n=POPULATION_SIZE)
        
        # 初始化种群，记录来源
        self.population = []
        for pg in prompt_groups:
            self.population.append({
                'prompt_group': pg,
                'source': 'initialization',
                'parent_ids': [],
                'token_usage': {} # 记录生成该 prompt 的 token 消耗 (分解阶段暂未精确分配到每个个体)
            })

        # 初始化日志和反思历史
        evolution_log = []
        reflection_history = []
        
        for generation in range(MAX_GENERATIONS):
            print(f"\n=== Generation {generation + 1} ===")
            
            # 2. 生成与评估
            image_paths = {}
            for i, ind in enumerate(self.population):
                # 如果尚未生成图像，则生成
                if 'image_path' not in ind:
                    # 生成图像
                    path, v_usage = self.generator.generate(ind['prompt_group'], i, generation, target_prompt=initial_prompt, quality=VLM_QUALITY)
                    ind['image_path'] = path
                    ind['token_usage'] = v_usage # 记录 VLM usage
                    
                    # 累加 VLM tokens
                    self.total_vlm_tokens += v_usage.get('total_tokens', 0)
                    image_paths[i] = path
                    
                    # 记录日志
                    log_entry = {
                        "generation": generation + 1,
                        "individual_id": i,
                        "prompt": ind['prompt_group'].dimensions,
                        "full_prompt_str": ind['prompt_group'].to_prompt(),
                        "source": ind.get('source', 'unknown'),
                        "model": VLM_MODEL,
                        "image_path": path,
                        "token_usage": ind.get('token_usage', {})
                    }
                    evolution_log.append(log_entry)
                    
                    # 将图像复制到 evolution_images 目录 (如果 generator 没直接放那里)
                    # generator 目前放在 output_dir，我们需要确保它指向 EVOLUTION_IMAGES_DIR
                    # 或者在这里做移动。为了简单，我们在 generator 初始化时指定 EVOLUTION_IMAGES_DIR
                
                # [FIX] 无论是否新生成，都要加入 image_paths 以便评估
                if 'image_path' in ind:
                    image_paths[i] = ind['image_path']
            
            # 保存日志
            with open(self.log_file, 'w') as f:
                json.dump(evolution_log, f, indent=4)

            # 运行评估 (仅评估没有指标的个体)
            image_paths_to_eval = {}
            for i, ind in enumerate(self.population):
                # 如果没有 metrics 或者 metrics 为空，则需要评估
                if 'metrics' not in ind or not ind['metrics']:
                    if 'image_path' in ind:
                        image_paths_to_eval[i] = ind['image_path']
            
            if image_paths_to_eval:
                print(f"Evaluating {len(image_paths_to_eval)} new images...")
                self.evaluator.prepare_samples(image_paths_to_eval)
                raw_results = self.evaluator.evaluate()
                detailed_metrics = self.evaluator.parse_detailed_metrics(raw_results)
                
                # 映射结果回种群索引
                # 1. 获取参与评估的路径列表
                paths_list = list(image_paths_to_eval.values())
                
                # 2. 按照 BLIP_vqa 的逻辑排序 (根据文件名末尾的 unique_id)
                # filename format: "{safe_prompt}_{unique_id}.png"
                def get_sort_key(filename):
                    try:
                        return int(filename.split("_")[-1].split('.')[0])
                    except (IndexError, ValueError):
                        return 0 # Should not happen if format is correct
                    
                paths_list.sort(key=lambda p: get_sort_key(os.path.basename(p)))
                
                # 3. 创建 question_id 到路径的映射
                # VQA/CLIP use 0-based Index. PSM/UniDet use File ID (parsed from filename).
                index_to_path = {i: p for i, p in enumerate(paths_list)}
                fileid_to_path = {}
                for p in paths_list:
                    fid = get_sort_key(os.path.basename(p))
                    fileid_to_path[fid] = p
                
                # 4. 创建路径到种群索引的映射
                path_to_pop_idx = {v: k for k, v in image_paths_to_eval.items()}
                
                # 5. 分配指标
                for qid, metrics in detailed_metrics.items():
                    target_path = None
                    
                    # Try lookup by Index (VQA/CLIP style)
                    if qid in index_to_path:
                        target_path = index_to_path[qid]
                    
                    # Try lookup by File ID (PSM/UniDet style)
                    # Note: qid is integer.
                    elif qid in fileid_to_path:
                        target_path = fileid_to_path[qid]
                        
                    if target_path and target_path in path_to_pop_idx:
                        pop_idx = path_to_pop_idx[target_path]
                        
                        # Merge metrics instead of overwrite (since VQA and PSM might come in different entries? 
                        # No, parse_detailed_metrics groups by QID. 
                        # BUT wait: VQA qid=0 and PSM qid=10000 refer to SAME image.
                        # distinct keys in detailed_metrics: 0 and 10000.
                        # So we visit this block TWICE for the same pop_idx.
                        # Once with qid=0 (VQA data), once with qid=10000 (PSM data).
                        # We must MERGE.
                        if 'metrics' not in self.population[pop_idx] or not self.population[pop_idx]['metrics']:
                             self.population[pop_idx]['metrics'] = {}
                        
                        # Debug: Print what we are merging
                        print(f"Merging metrics for pop_idx {pop_idx} (QID {qid}, ID type: {'Index' if qid in index_to_path else 'FileID'}): {list(metrics.keys())}")
                        
                        self.population[pop_idx]['metrics'].update(metrics)
                    else:
                        print(f"Warning: Metrics for QID {qid} could not be mapped to any individual. (FileID map keys: {list(fileid_to_path.keys())}, Index map keys: {list(index_to_path.keys())})")
            else:
                print("No new images to evaluate.")

            # 分配适应度并更新日志
            for i, ind in enumerate(self.population):
                # 获取该个体的详细指标 (可能来自本次评估，也可能来自之前)
                ind_metrics = ind.get('metrics', {})
                
                # 计算适应度 (使用 normalized helper)
                ind['fitness'] = self._calculate_fitness(ind_metrics)
                
                # [FIX] 更新日志中的 metrics 和 fitness
                for entry in evolution_log:
                    if entry['generation'] == generation + 1 and entry['individual_id'] == i:
                        entry['metrics'] = ind_metrics
                        entry['fitness'] = ind['fitness']
                        break
            
            # 再次保存日志以包含指标
            with open(self.log_file, 'w') as f:
                json.dump(evolution_log, f, indent=4)
            
            # 裁剪种群 (Pruning)
            # 如果种群数量超过 POPULATION_SIZE，保留最好的
            if len(self.population) > POPULATION_SIZE:
                self.population.sort(key=lambda x: x.get('fitness', 0), reverse=True)
                self.population = self.population[:POPULATION_SIZE]
                print(f"Population pruned to top {POPULATION_SIZE} individuals.")

            # 3. 反思
            previous_reflection = reflection_history[-1] if reflection_history else None
            reflection, r_usage = self.reflector.reflect(self.population, previous_reflection=previous_reflection)
            self.total_llm_tokens += r_usage.get('total_tokens', 0)
            print(f"Reflection: {reflection}")
            
            # 保存反思
            reflection_history.append(reflection)
            with open(self.reflection_file, 'w') as f:
                json.dump(reflection_history, f, indent=4)
            
            # 4. 选择 (Selection)
            # 按 fitness 排序
            sorted_pop = sorted(self.population, key=lambda x: x.get('fitness', 0), reverse=True)
            parents = sorted_pop[:PARENTS_SIZE]
            
            if not parents:
                print("Error: No parents selected. Terminating evolution.")
                break

            # 5. 交叉与变异 (生成并评估中间结果)
            print("--- Generating Optimized Child ---")
            
            # 定义维度到指标的映射表
            metric_mapping = {
                "object": ["VQA"],
                "subject": ["VQA"],
                "color": ["VQA"],
                "texture": ["VQA"],
                "shape": ["VQA"],
                "spatial": ["2D_Spatial", "3D_Spatial"],
                "position": ["2D_Spatial", "3D_Spatial"],
                "relationship": ["2D_Spatial", "3D_Spatial"],
                "action": ["CLIP_Similarity"],
                "activity": ["CLIP_Similarity"],
                "style": ["CLIP_Similarity"],
                "background": ["CLIP_Similarity"]
            }
            
            # 5.1 交叉 (Crossover)
            child_pg = self.crossover.execute_optimized(parents, metric_mapping)
            crossover_ind = {
                'prompt_group': child_pg,
                'source': 'crossover_optimized',
                'token_usage': {}, # 交叉不消耗 token
                'parent_ids': [self.population.index(p) for p in parents]
            }
            
            # 评估交叉子代
            print("Evaluating Crossover Child...")
            self._process_individual(crossover_ind, len(self.population), generation, initial_prompt, evolution_log)
            self.population.append(crossover_ind)
            
            # 5.2 变异 (Mutation)
            # 基于交叉子代进行变异
            mutated_pg, m_usage = self.mutator.mutate(child_pg, reflection_history)
            self.total_llm_tokens += m_usage.get('total_tokens', 0)
            mutated_ind = {
                'prompt_group': mutated_pg,
                'source': 'mutation_after_crossover',
                'token_usage': m_usage,
                'parent_ids': [len(self.population) - 1] # Parent is the crossover child
            }
            
            # 评估变异子代
            print("Evaluating Mutated Child...")
            self._process_individual(mutated_ind, len(self.population), generation, initial_prompt, evolution_log)
            self.population.append(mutated_ind)
            
            # 6. 裁剪 (Pruning)
            # 此时种群增加了 2 个，需要裁剪回 POPULATION_SIZE
            if len(self.population) > POPULATION_SIZE:
                self.population.sort(key=lambda x: x.get('fitness', 0), reverse=True)
                self.population = self.population[:POPULATION_SIZE]
                print(f"Population pruned to top {POPULATION_SIZE} individuals.")

        print("\n=== Evolution Complete ===")
        if not self.population:
            print("Evolution failed: Population is empty.")
            return {
                "best_prompt": initial_prompt, 
                "best_fitness": 0.0,
                "final_image_path": "",
                "metrics": {},
                "total_llm_tokens": self.total_llm_tokens,
                "total_vlm_tokens": self.total_vlm_tokens
            }

        # 找出最终最优个体
        best_ind = sorted(self.population, key=lambda x: x.get('fitness', 0), reverse=True)[0]
        print(f"Best Prompt: {best_ind['prompt_group'].to_prompt()}")
        
        # 保存最终最优图像到 FINAL_IMAGES_DIR
        import shutil
        final_image_path = ""
        if 'image_path' in best_ind and os.path.exists(best_ind['image_path']):
            ext = os.path.splitext(best_ind['image_path'])[1]
            
            # Construct filename from initial_prompt
            filename_prompt = initial_prompt
            if len(filename_prompt) > 100:
                filename_prompt = filename_prompt[:100]
            safe_prompt = filename_prompt.replace("/", "").replace("\\", "").replace("_", " ")
            
            final_image_path = os.path.join(self.final_images_dir, f"{safe_prompt}{ext}")
            shutil.copy(best_ind['image_path'], final_image_path)
            print(f"Final best image saved to: {final_image_path}")

        # [NEW] Save summary result with crash status
        prompt_result = {
             "best_prompt": best_ind['prompt_group'].to_prompt(),
             "best_fitness": best_ind.get('fitness', 0),
             "metrics": best_ind.get('metrics', {}),
             "crash_occurred": self.generator.network_error_occurred
        }
        with open(os.path.join(self.output_dir, "prompt_result.json"), "w") as f:
            json.dump(prompt_result, f, indent=4)

        return {
            "best_prompt": best_ind['prompt_group'].to_prompt(),
            "best_fitness": best_ind.get('fitness', 0),
            "final_image_path": final_image_path,
            "metrics": best_ind.get('metrics', {}),
            "total_llm_tokens": self.total_llm_tokens,
            "total_vlm_tokens": self.total_vlm_tokens
        }

    def _process_individual(self, ind: Dict[str, Any], index: int, generation: int, target_prompt: str, log_list: list):
        """
        辅助方法：为单个个体生成图像、评估并计算适应度。
        """
        # 1. 生成图像
        if 'image_path' not in ind:
            path, v_usage = self.generator.generate(ind['prompt_group'], index, generation, target_prompt=target_prompt, quality=VLM_QUALITY)
            ind['image_path'] = path
            ind['token_usage'] = v_usage
            
            # 记录日志
            log_entry = {
                "generation": generation + 1,
                "individual_id": index,
                "prompt": ind['prompt_group'].dimensions,
                "full_prompt_str": ind['prompt_group'].to_prompt(),
                "source": ind.get('source', 'unknown'),
                "model": VLM_MODEL,
                "image_path": path,
                "token_usage": ind.get('token_usage', {})
            }
            log_list.append(log_entry)
            
            # 保存日志
            with open(self.log_file, 'w') as f:
                json.dump(log_list, f, indent=4)

        # 2. 评估
        # 准备样本 (只包含当前个体)
        self.evaluator.prepare_samples({0: ind['image_path']})
        raw_results = self.evaluator.evaluate()
        detailed_metrics = self.evaluator.parse_detailed_metrics(raw_results)
        
        # 3. 计算适应度
        # [FIX] Merge all metrics found (since we only eval one image, all results belong to it)
        # Some are under ID 0 (VQA), some under FileID (PSM)
        ind_metrics = {}
        for qid, metrics in detailed_metrics.items():
            ind_metrics.update(metrics)
            
        ind['metrics'] = ind_metrics
        
        ind['fitness'] = self._calculate_fitness(ind_metrics)
        
        # [FIX] 更新日志中的 metrics 和 fitness
        # log_list 的最后一个 entry 应该是当前个体的
        if log_list:
            last_entry = log_list[-1]
            if last_entry['individual_id'] == index and last_entry['generation'] == generation + 1:
                last_entry['metrics'] = ind['metrics']
                last_entry['fitness'] = ind['fitness']
                
                # 再次保存日志
                with open(self.log_file, 'w') as f:
                    json.dump(log_list, f, indent=4)
        
        print(f"Individual processed. Fitness: {ind['fitness']:.4f}")
