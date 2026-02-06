from typing import List, Dict, Any
from llm.client import LLMClient
from llm.decomposer import PromptGroup

class Reflector:
    def __init__(self, client: LLMClient):
        self.client = client

    def reflect(self, population: List[Dict[str, Any]], previous_reflection: str = None) -> tuple[str, Dict[str, int]]:
        """
        分析种群的表现并生成洞察。
        population: 包含 {'prompt_group': PromptGroup, 'fitness': float, 'metrics': dict} 的字典列表
        previous_reflection: 上一轮的反思总结
        """
        # 按适应度排序
        sorted_pop = sorted(population, key=lambda x: x.get('fitness', 0), reverse=True)
        
        # 为 LLM 准备摘要
        summary = "Current Population Performance:\n"
        for i, ind in enumerate(sorted_pop):
            pg = ind['prompt_group']
            summary += f"Rank {i+1} (Fitness: {ind.get('fitness', 0):.4f}): {pg.dimensions}\n"
            
        system_prompt = (
            "You are an AI optimization assistant. Your goal is to iteratively refine a 'Reflection' that guides prompt evolution. "
            "You will be provided with the Previous Reflection (if any) and the Current Population Performance. "
            "1. Analyze the current performance to identify new patterns (what works, what doesn't). "
            "2. Synthesize these new insights with the Previous Reflection. "
            "3. Discard any old hypotheses that are contradicted by new data. "
            "4. Output a SINGLE, consolidated reflection that contains all valid insights from the past and present. "
            "This output will be used as the sole context for the next mutation step."
        )
        
        user_content = summary
        if previous_reflection:
            user_content = f"Previous Reflection:\n{previous_reflection}\n\n" + user_content
        
        reflection, usage = self.client.chat_completion([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ])
        
        return reflection, usage
