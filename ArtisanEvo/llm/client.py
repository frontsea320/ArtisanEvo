import os
import requests
import json
from typing import List, Dict, Any, Optional

from config import MOCK_MODE, LLM_API_TYPE, LLM_API_VERSION

class LLMClient:
    def __init__(self, api_key: str, base_url: str, model: str, api_type: str = LLM_API_TYPE, api_version: str = LLM_API_VERSION):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.api_type = api_type.lower()
        self.api_version = api_version
        
        self.headers = {
            "Content-Type": "application/json"
        }
        if self.api_type == "azure":
            self.headers["api-key"] = self.api_key
        else:
            self.headers["Authorization"] = f"Bearer {self.api_key}"

    def chat_completion(self, messages: List[Dict[str, str]], temperature: float = 1) -> tuple[str, Dict[str, int]]:
        """
        向 LLM 发送聊天补全请求。
        返回: (content, usage_dict)
        """
        if MOCK_MODE:
            return "Mock reflection: The prompts with detailed texture descriptions performed better.", {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}

        # 处理 base_url 可能带有的尾部斜杠
        # base_url = self.base_url.rstrip('/')
        
        if self.api_type == "azure":
            # Azure URL format: https://{your-resource-name}.openai.azure.com/openai/deployments/{deployment-id}/chat/completions?api-version={api_version}
            # Assuming base_url is https://{your-resource-name}.openai.azure.com/openai/deployments/{deployment-id} OR just the endpoint base
            # Usually users provide the full endpoint up to /chat/completions or just the base.
            # Let's assume the user provides the base URL compatible with OpenAI client or just the resource endpoint.
            # If the user provided a full OpenAI-style URL for Azure, we might need to adjust.
            # But typically Azure requires: {base_url}/chat/completions?api-version={version}
            # If base_url already contains /openai/v1, we might need to strip it or handle it.
            # Let's assume standard OpenAI-like usage where base_url is the endpoint.
            
            # Common Azure pattern: https://RESOURCE.openai.azure.com/openai/deployments/DEPLOYMENT_NAME
            # url = f"{base_url}/chat/completions?api-version={self.api_version}"
            # Reverting to simple append as per user request
            # url = f"{base_url}/chat/completions"
            url = self.base_url
        else:
            # url = f"{base_url}/chat/completions"
            url = self.base_url
            
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature
        }

        # # 如果是 gpt-5 系列模型，添加降低推理的参数
        # if "gpt-5" in self.model:
        #     payload["reasoning"] = {"effort": "low"}
        
        # Azure doesn't always need 'model' in payload if it's in the URL (deployment name), 
        # but OpenAI does. Azure ignores it if present usually.
        # if self.api_type != "azure":
        #      payload["model"] = self.model

        try:
            response = requests.post(url, headers=self.headers, json=payload)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            return content, usage
        except requests.exceptions.RequestException as e:
            print(f"Error calling LLM API: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"Response content: {e.response.text}")
            return "", {}

    def generate_json(self, prompt: str, system_prompt: str = "You are a helpful assistant.") -> tuple[Dict[str, Any], Dict[str, int]]:
        """
        获取 LLM 的 JSON 输出的辅助函数。
        尝试将响应解析为 JSON。
        返回: (json_data, usage_dict)
        """
        if MOCK_MODE:
            # 根据上下文返回虚拟 JSON (简单的启发式或通用返回)
            usage = {"prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100}
            if "variations" in system_prompt or "variations" in prompt:
                return {
                    "variations": [
                        {
                            "object": "futuristic city",
                            "color": "neon blue and pink",
                            "shape": "towering",
                            "texture": "metallic",
                            "numeracy": "many",
                            "spatial-relations": "below",
                            "Non-spatial-relations": "glowing"
                        }
                    ] * 5 # 返回 5 个重复项用于测试
                }, usage
            else:
                return {"object": "mutated object", "color": "mutated color"}, usage

        messages = [
            {"role": "system", "content": system_prompt + "\nRespond strictly in JSON format."},
            {"role": "user", "content": prompt}
        ]
        
        content, usage = self.chat_completion(messages, temperature=1)
        
        if not content:
            return {}, usage

        # 简单的清理，处理 markdown 代码块
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
            
        try:
            return json.loads(content), usage
        except json.JSONDecodeError:
            print(f"Failed to parse JSON response: {content}")
            return {}, usage
