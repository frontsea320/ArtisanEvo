import os
import json
import shutil
import re

# 路径配置
DATASET_PATH = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/dataset/complexdata_part_00.json"
SD_OUTPUT_DIR = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/other_method/outputs/nano_banana2"
SCORE_BASE = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/score"


def extract_description(filename):
    """
    从文件名中提取描述部分（去掉末尾的 _数字.png）
    例如: "abc_123.png" -> "abc"
    """
    if not filename.endswith('.png'):
        return None
    # 移除 .png
    stem = filename[:-4]
    # 用正则移除末尾的 _数字（可能多位）
    match = re.search(r'^(.*)_\d+$', stem)
    if match:
        return match.group(1)
    else:
        # 如果没有 _数字，整个 stem 就是描述
        return stem


def main():
    # 1. 读取 JSON 数据
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    prompts = list(data.keys())
    print(f"共加载 {len(prompts)} 个 prompt")

    # 2. 获取所有 PNG 文件列表
    png_files = [f for f in os.listdir(SD_OUTPUT_DIR) if f.endswith('.png')]
    print(f"在 {SD_OUTPUT_DIR} 中找到 {len(png_files)} 张 PNG 图片")

    # 构建映射：idx -> 匹配的文件名
    prompt_to_file = {}

    # 预处理：为加速，可以建立一个 set 或 list，但 100 条不多，直接遍历
    for png in png_files:
        desc = extract_description(png)
        if desc is None:
            continue

        # 查找哪个 prompt 以 desc 开头
        matched_idx = None
        for idx, prompt in enumerate(prompts):
            # 注意：prompt 可能比 desc 长，我们检查 prompt 是否以 desc 开头
            if prompt.startswith(desc):
                if matched_idx is not None:
                    print(f"[警告] 图片 {png} 匹配到多个 prompt: {matched_idx} 和 {idx}")
                matched_idx = idx

        if matched_idx is not None:
            if matched_idx in prompt_to_file:
                print(f"[警告] prompt_{matched_idx} 已有匹配，新匹配: {png}")
            else:
                prompt_to_file[matched_idx] = png

    print(f"成功匹配 {len(prompt_to_file)} / {len(prompts)} 个 prompt")

    # 3. 复制到 score 目录，命名为 2.png
    for idx, prompt in enumerate(prompts):
        if idx not in prompt_to_file:
            print(f"[跳过] 未找到匹配图片: prompt_{idx}")
            continue

        src_path = os.path.join(SD_OUTPUT_DIR, prompt_to_file[idx])
        target_dir = os.path.join(SCORE_BASE, f"point_{idx}")
        target_path = os.path.join(target_dir, "3.png")

        os.makedirs(target_dir, exist_ok=True)

        try:
            shutil.copy2(src_path, target_path)
            print(f"[成功] 复制 {prompt_to_file[idx]} -> {target_path}")
        except Exception as e:
            print(f"[错误] 复制失败: {e}")

    print("✅ nano_banana2 图片复制完成！")


if __name__ == "__main__":
    main()