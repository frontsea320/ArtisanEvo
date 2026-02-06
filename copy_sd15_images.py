import os
import json
import shutil
from pathlib import Path

# 路径配置
DATASET_PATH = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/dataset/complexdata_part_00.json"
# SD_OUTPUT_DIR = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/other_method/outputs/stable-diffusion-v1.5"
# SD_OUTPUT_DIR = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/other_method/outputs/flux"
SD_OUTPUT_DIR = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/other_method/outputs/hunyuan"
SCORE_BASE = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/score"


def main():
    # 1. 读取 JSON 数据
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    prompts = list(data.keys())
    print(f"共加载 {len(prompts)} 个 prompt")

    # 2. 获取所有 PNG 文件列表
    png_files = [f for f in os.listdir(SD_OUTPUT_DIR) if f.endswith('.png')]
    print(f"在 {SD_OUTPUT_DIR} 中找到 {len(png_files)} 张 PNG 图片")

    # 构建一个映射：prompt -> 匹配的文件名
    prompt_to_file = {}
    for png in png_files:
        for idx, prompt in enumerate(prompts):
            # 检查文件名是否以 prompt 开头（prompt 本身带句号）
            if png.startswith(prompt):
                if idx in prompt_to_file:
                    print(f"[警告] prompt_{idx} 找到多个匹配: {prompt_to_file[idx]}, {png}")
                else:
                    prompt_to_file[idx] = png
                break  # 一个文件只匹配一个 prompt

    print(f"成功匹配 {len(prompt_to_file)} / {len(prompts)} 个 prompt")

    # 3. 复制到 score 目录
    for idx, prompt in enumerate(prompts):
        if idx not in prompt_to_file:
            print(f"[跳过] 未找到匹配图片: prompt_{idx}")
            continue

        src_path = os.path.join(SD_OUTPUT_DIR, prompt_to_file[idx])
        target_dir = os.path.join(SCORE_BASE, f"point_{idx}")
        target_path = os.path.join(target_dir, "5.png")

        # 创建目标目录
        os.makedirs(target_dir, exist_ok=True)

        # 复制文件
        try:
            shutil.copy2(src_path, target_path)
            print(f"[成功] 复制 {prompt_to_file[idx]} -> {target_path}")
        except Exception as e:
            print(f"[错误] 复制失败: {e}")

    print("✅ SD1.5 图片复制完成！")


if __name__ == "__main__":
    main()