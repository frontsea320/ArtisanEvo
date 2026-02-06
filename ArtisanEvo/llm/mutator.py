from typing import Dict
from llm.client import LLMClient
from llm.decomposer import PromptGroup

class Mutator:
    def __init__(self, client: LLMClient):
        self.client = client

    def mutate(self, prompt_group: PromptGroup, reflection_history: list, target_dimensions: list = None) -> tuple[PromptGroup, Dict[str, int]]:
        """
        根据反思历史对提示词组的特定维度进行变异。
        reflection_history: 历史反思信息的列表
        """
        if target_dimensions is None:
            # 如果未指定，默认变异所有维度，或让 LLM 决定
            target_dimensions = list(prompt_group.dimensions.keys())

        # 使用最新的反思 (因为它已经包含了之前的见解)
        reflection_text = ""
        if reflection_history:
            reflection_text = f"Latest Reflection:\n{reflection_history[-1]}\n"

        system_prompt = (
            "You are an expert prompt engineer. Your goal is to improve a prompt's instruction following capability. "
            "You will be given a current prompt decomposition and a history of reflections on performance. "
            "Please rewrite the specified dimensions to improve them, keeping others unchanged. "
            "Return a JSON object with the updated dimensions."
        )

        user_prompt = (
            f"Current Dimensions: {prompt_group.dimensions}\n"
            f"Reflection History:\n{reflection_text}\n"
            f"Target Dimensions to Mutate: {target_dimensions}\n"
        )

        data, usage = self.client.generate_json(user_prompt, system_prompt)
        
        new_dims = prompt_group.dimensions.copy()
        for k, v in data.items():
            if k in new_dims:
                new_dims[k] = v
                
        return PromptGroup(new_dims), usage
