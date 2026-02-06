from typing import List, Dict
from llm.client import LLMClient

class PromptGroup:
    def __init__(self, dimensions: Dict[str, str]):
        self.dimensions = dimensions
        # 预期的键: object, color, shape, texture, numeracy, spatial-relations, Non-spatial-relations

    def to_prompt(self) -> str:
        """将维度组合成单个提示词字符串。"""
        # 目前只是简单的拼接，可以改进为更自然的语言
        parts = []
        for key, value in self.dimensions.items():
            if isinstance(value, list):
                value = ", ".join([str(v) for v in value])
            elif not isinstance(value, str):
                value = str(value)
            
            if value and value.lower() != "none":
                parts.append(f"{key}: {value}")
        return ", ".join(parts)
    
    def __repr__(self):
        return f"PromptGroup({self.dimensions})"

class PromptDecomposer:
    def __init__(self, client: LLMClient):
        self.client = client
        self.dimensions = [
            "object", "color", "shape", "texture", "numeracy", 
            "spatial-relations", "Non-spatial-relations"
        ]

    def decompose(self, original_prompt: str, n: int = 1) -> List[PromptGroup]:
        """
        将原始提示词分解为 N 个语义维度的变体。
        现在改为循环调用 N 次，每次生成 1 个，以避免 JSON 截断问题。
        """
        results = []
        
        # System prompt for SINGLE variation generation
        system_prompt = (
            "You are an expert in image prompt engineering. "
            "Your task is to decompose a user prompt into 7 specific semantic dimensions: "
            "object, color, shape, texture, numeracy, spatial-relations, Non-spatial-relations. "
            "For ALL semantic dimensions (especially numeracy, spatial-relations, Non-spatial-relations, color, texture, shape), "
            "you MUST include the specific subject or context associated with that attribute or relation. "
            "Do NOT output isolated adjectives, numbers, or prepositions. "
            "Examples: "
            "- numeracy: '2 cats' (not just '2') "
            "- spatial-relations: 'cat on the mat' (not just 'on') "
            "- Non-spatial-relations: 'girl looking at dog' (not just 'looking at') "
            "- color: 'red car' (not just 'red') "
            "Please generate 1 distinct variation of this decomposition. "
            "The variation should capture the essence of the original prompt but may emphasize different details or phrasing "
            "to explore the semantic space. "
            "Return a JSON object containing the 7 keys directly."
        )

        for i in range(n):
            # To encourage diversity, we can mention it's variation i+1, 
            # though without history the LLM treats each independently.
            # Ideally we would feed back previous results, but valid JSON parsing is priority.
            user_prompt = f"Original Prompt: \"{original_prompt}\"\n\nGenerate variation {i+1}."

            data, usage = self.client.generate_json(user_prompt, system_prompt)
            # Log usage if needed
            # print(f"Decomposition {i+1} Usage: {usage}")
            
            # Handle both wrapped {"variations": [...]} and flat object cases for robustness
            if "variations" in data and isinstance(data["variations"], list) and len(data["variations"]) > 0:
                src = data["variations"][0]
            else:
                src = data

            # Extract dimensions
            dims = {k: src.get(k, "") for k in self.dimensions}
            results.append(PromptGroup(dims))
            
        return results
