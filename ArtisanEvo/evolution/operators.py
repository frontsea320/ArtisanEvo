import random
from typing import List, Dict, Any
from llm.decomposer import PromptGroup

class Crossover:
    def __init__(self):
        pass

    def execute(self, parents: List[Dict[str, Any]]) -> PromptGroup:
        """
        组合多个父代的维度以创建一个子代。
        parents: 包含 {'prompt_group': PromptGroup, 'fitness': float, ...} 的字典列表
        """
        child_dims = {}
        keys = parents[0]['prompt_group'].dimensions.keys()
        
        for key in keys:
            # 随机选择一个父代
            parent = random.choice(parents)
            child_dims[key] = parent['prompt_group'].dimensions[key]
            
        return PromptGroup(child_dims)

    def execute_optimized(self, parents: List[Dict[str, Any]], metric_mapping: Dict[str, List[str]]) -> PromptGroup:
        """
        优化的交叉策略：
        对于每个维度，根据 metric_mapping 找到对应的评估指标。
        在父代中，选择在该指标上得分最高的父代，继承其维度值。
        如果一个维度对应多个指标，则取这些指标的平均分进行比较。
        
        parents: 包含 {'prompt_group': PromptGroup, 'metrics': {'VQA': 0.8, ...}, ...} 的字典列表
        metric_mapping: {dimension_name: [metric_key1, metric_key2], ...}
        """
        if not parents:
            return None
            
        child_dims = {}
        # 获取所有可能的维度键 (假设所有父代维度结构相似，取第一个)
        keys = parents[0]['prompt_group'].dimensions.keys()
        
        for dim_key in keys:
            # 1. 确定该维度对应的指标
            target_metrics = []
            # 模糊匹配：如果 mapping 中的 key 是 dim_key 的子串或反之
            # 这里简单起见，假设 mapping key 包含在 dim_key 中 (例如 'color' in 'object_color')
            # 或者 dim_key 包含在 mapping key 中
            
            # 优先精确匹配
            if dim_key in metric_mapping:
                target_metrics = metric_mapping[dim_key]
            else:
                # 模糊匹配
                for map_k, map_v in metric_mapping.items():
                    if map_k.lower() in dim_key.lower():
                        target_metrics = map_v
                        break
            
            # 如果没有找到映射，使用默认指标 (例如 'CLIP_Similarity')
            if not target_metrics:
                target_metrics = ["CLIP_Similarity"]
                
            # 2. 在父代中寻找最佳者
            best_parent = None
            best_score = -1.0
            
            for parent in parents:
                # 计算该父代在 target_metrics 上的平均分
                current_score = 0.0
                count = 0
                parent_metrics = parent.get('metrics', {})
                
                for metric in target_metrics:
                    if metric in parent_metrics:
                        current_score += parent_metrics[metric]
                        count += 1
                
                avg_score = current_score / count if count > 0 else 0.0
                
                if avg_score > best_score:
                    best_score = avg_score
                    best_parent = parent
            
            # 3. 继承
            if best_parent:
                child_dims[dim_key] = best_parent['prompt_group'].dimensions[dim_key]
            else:
                # Fallback: 随机
                child_dims[dim_key] = random.choice(parents)['prompt_group'].dimensions[dim_key]
                
        return PromptGroup(child_dims)
