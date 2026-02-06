import os
import time
import requests
import base64
from pathlib import Path
from llm.decomposer import PromptGroup

from config import MOCK_MODE, LLM_API_TYPE, LLM_API_VERSION, VLM_EDIT_BASE_URL
from PIL import Image, ImageDraw

class ImageGenerator:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        output_dir: str,
        api_type: str = LLM_API_TYPE,
        api_version: str = LLM_API_VERSION,
        edit_base_url: str = VLM_EDIT_BASE_URL,
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.edit_base_url = edit_base_url
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.api_type = api_type.lower()
        self.api_version = api_version
        self.network_error_occurred = False

    def generate_from_image(
        self,
        image_path: str,
        prompt: str,
        output_name: str,
        quality: str = "standard",
        size: str = "1024x1024",
        n: int = 1,
    ) -> tuple[str, dict]:
        """
        根据输入图片 + 文本引导生成图像（img2img）。
        返回: (图像路径, token_usage)
        """
        if not self.edit_base_url:
            raise ValueError("edit_base_url is not set; please configure VLM_EDIT_BASE_URL.")

        # 估算 token 使用量（图片 token 仍按配置估算）
        from config import VLM_IMAGE_TOKEN_COST
        prompt_tokens = len(prompt) // 4
        token_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": VLM_IMAGE_TOKEN_COST,
            "total_tokens": prompt_tokens + VLM_IMAGE_TOKEN_COST,
        }

        filepath = self.output_dir / output_name
        if filepath.exists():
            return str(filepath.absolute()), token_usage

        if MOCK_MODE:
            img = Image.new('RGB', (512, 512), color=(73, 109, 137))
            d = ImageDraw.Draw(img)
            d.text((10, 10), "Mock Image\nimg2img", fill=(255, 255, 0))
            img.save(filepath)
            return str(filepath.absolute()), token_usage

        if self.api_type == "azure":
            url = self.edit_base_url
            headers = {
                "api-key": self.api_key,
            }
        else:
            url = self.edit_base_url
            headers = {
                "Authorization": f"Bearer {self.api_key}",
            }

        data = {
            "model": self.model,
            "prompt": prompt,
            "n": n,
            "size": size,
            "quality": quality,
        }

        max_retries = 3
        for attempt in range(max_retries):
            try:
                if "your_" in self.api_key:
                    print("Warning: Using dummy API key. Skipping actual generation.")
                    return "", {}

                with open(image_path, "rb") as f:
                    files = {"image": f}
                    response = requests.post(url, headers=headers, data=data, files=files, timeout=120)
                response.raise_for_status()
                data = response.json()

                if "data" in data and len(data["data"]) > 0:
                    if "b64_json" in data["data"][0]:
                        b64_data = data["data"][0]["b64_json"]
                        image_data = base64.b64decode(b64_data)
                    elif "url" in data["data"][0]:
                        image_url = data["data"][0]["url"]
                        print(f"Downloading image from: {image_url}")
                        img_response = requests.get(image_url, timeout=120)
                        img_response.raise_for_status()
                        image_data = img_response.content
                    else:
                        print("Error: No image data found in response.")
                        return "", {}
                else:
                    print("Error: Invalid response format.")
                    return "", {}

                with open(filepath, "wb") as out_f:
                    out_f.write(image_data)
                return str(filepath.absolute()), token_usage
            except Exception as e:
                print(f"VLM Edit Error (Attempt {attempt+1}): {e}")
                self.network_error_occurred = True
                if attempt < max_retries - 1:
                    time.sleep(5)
                else:
                    print("All attempts failed.")
                    return "", {}

    def generate(self, prompt_group: PromptGroup, index: int, generation_id: int, target_prompt: str = None, quality: str = "standard") -> tuple[str, dict]:
        """
        根据提示词组生成图像。
        target_prompt: 原始目标提示词 (用于文件名生成和评估)
        quality: 图像质量 ("standard" or "high")
        返回: (图像路径, token_usage)
        """

        prompt = prompt_group.to_prompt()
        print(f"Generating image for prompt: {prompt}")

        # Construct filename with prompt for T2I-CompBench evaluation
        # Use target_prompt if available, otherwise use evolved prompt (truncated)
        if target_prompt:
            filename_prompt = target_prompt
        else:
            filename_prompt = prompt

        # Truncate before sanitization to ensure filename length is within limits
        # Filesystem limit is usually 255 bytes. 100 chars is safe.
        if len(filename_prompt) > 100:
            filename_prompt = filename_prompt[:100]

        # Sanitize prompt: remove invalid characters but keep spaces
        safe_prompt = filename_prompt.replace("/", "").replace("\\", "").replace("_", " ")
        # Create a unique ID from generation and index
        unique_id = generation_id * 10000 + index
        filename = f"{safe_prompt}_{unique_id}.png"
        filepath = self.output_dir / filename
        
        # Calculate estimated token usage
        # Prompt tokens (approx 1 token per 4 chars) + Image cost
        from config import VLM_IMAGE_TOKEN_COST
        prompt_tokens = len(prompt) // 4
        token_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": VLM_IMAGE_TOKEN_COST,
            "total_tokens": prompt_tokens + VLM_IMAGE_TOKEN_COST
        }

        # Check if file already exists
        if filepath.exists():
            return str(filepath.absolute()), token_usage
        
        if MOCK_MODE:
            # 创建虚拟图像
            img = Image.new('RGB', (512, 512), color = (73, 109, 137))
            d = ImageDraw.Draw(img)
            d.text((10,10), f"Mock Image\nGen {generation_id} Idx {index}", fill=(255,255,0))
            img.save(filepath)
            return str(filepath.absolute()), token_usage
        
        # 处理 base_url 可能带有的尾部斜杠
        # base_url = self.base_url.rstrip('/')

        if self.api_type == "azure":
            # Azure URL format: https://{base_url}/openai/deployments/{model}/images/generations?api-version={api_version}
            # 注意: Azure DALL-E 3 的 URL 结构通常是 .../images/generations
            # 但是 Azure OpenAI 的标准 chat 是 .../chat/completions
            # 对于 DALL-E 3，Azure 文档通常是: POST https://{resource}.openai.azure.com/openai/deployments/{deployment}/images/generations?api-version={api-version}
            # 如果 base_url 已经是 .../openai/v1 (OpenAI style) 或者 .../openai/deployments/{deployment} (Azure style provided by user?)
            # 假设用户提供的 base_url 是 endpoint (e.g. https://resource.openai.azure.com/openai/v1 or similar)
            # 我们尽量保持与 LLMClient 类似的逻辑。
            
            # url = f"{base_url}/images/generations?api-version={self.api_version}"
            # Reverting to simple append as per user request
            # url = f"{base_url}/images/generations"
            url = self.base_url
            headers = {
                "api-key": self.api_key,
                "Content-Type": "application/json"
            }
        else:
            # url = f"{base_url}/images/generations"
            url = self.base_url
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

        payload = {
            "model": self.model,
            "prompt": prompt,
            "n": 1,
            "size": "1024x1024",
            "quality": quality
        }

        import time
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # 为了测试，如果没有真实的 API key，我们可能需要 mock 或优雅处理失败。
                # 如果 API key 是 dummy 的，这里会失败。
                if "your_" in self.api_key:
                     print("Warning: Using dummy API key. Skipping actual generation.")
                     return "", {}

                response = requests.post(url, headers=headers, json=payload, timeout=120)
                response.raise_for_status()
                data = response.json()
                
                if "data" in data and len(data["data"]) > 0:
                    if "b64_json" in data["data"][0]:
                        b64_data = data["data"][0]["b64_json"]
                        image_data = base64.b64decode(b64_data)
                    elif "url" in data["data"][0]:
                        image_url = data["data"][0]["url"]
                        print(f"Downloading image from: {image_url}")
                        img_response = requests.get(image_url, timeout=120)
                        img_response.raise_for_status()
                        image_data = img_response.content
                    else:
                        print("Error: No image data found in response.")
                        return "", {}
                else:
                    print("Error: Invalid response format.")
                    return "", {}
                
                with open(filepath, "wb") as f:
                    f.write(image_data)
                    
                return str(filepath.absolute()), token_usage

            except Exception as e:
                print(f"VLM Error (Attempt {attempt+1}): {e}")
                self.network_error_occurred = True
                if attempt < max_retries - 1:
                    time.sleep(5)
                else:
                    print("All attempts failed.")
                    return "", {}
