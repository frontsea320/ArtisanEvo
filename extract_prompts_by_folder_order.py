# import os
# import json
#
# # 路径配置
# DATASET_PATH = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/dataset/complexdata_part_00.json"
# SCORE_DIR = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/score"
# OUTPUT_TXT = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/score/prompts_in_folder_order.txt"
#
#
# def main():
#     # 1. 读取 JSON 数据（保持插入顺序）
#     with open(DATASET_PATH, 'r', encoding='utf-8') as f:
#         data = json.load(f)
#
#     prompts = list(data.keys())
#     total_prompts = len(prompts)
#     print(f"共加载 {total_prompts} 个 prompt")
#
#     # 2. 获取所有 point_x 文件夹，并按文件夹名排序（字典序）
#     point_dirs = [d for d in os.listdir(SCORE_DIR) if d.startswith('point_')]
#     # 按名称排序（系统默认顺序）
#     point_dirs.sort()
#     print(f"检测到 {len(point_dirs)} 个 point_x 文件夹")
#     print("文件夹顺序:", point_dirs)
#
#     # 3. 按文件夹顺序提取对应 prompt
#     with open(OUTPUT_TXT, 'w', encoding='utf-8') as f_out:
#         for folder_name in point_dirs:
#             try:
#                 idx_str = folder_name.split('_')[1]
#                 idx = int(idx_str)
#                 if idx < len(prompts):
#                     f_out.write(prompts[idx] + '\n')
#                 else:
#                     print(f"[警告] 索引 {idx} 超出 JSON 范围（最大索引: {len(prompts) - 1}）")
#             except (ValueError, IndexError):
#                 print(f"[跳过] 无效文件夹名: {folder_name}")
#
#     print(f"✅ 已将 {len(point_dirs)} 条 prompt 按文件夹顺序写入: {OUTPUT_TXT}")
#
#
# if __name__ == "__main__":
#     main()

import os
import json

# 路径配置
DATASET_PATH = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/dataset/complexdata_part_00.json"
SCORE_DIR = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/score"

def main():
    # 1. 读取 JSON 数据（保持插入顺序）
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    prompts = list(data.keys())
    total_prompts = len(prompts)
    print(f"共加载 {total_prompts} 个 prompt")

    # 2. 获取所有 point_x 文件夹，并按名称排序（可选，不影响功能）
    point_dirs = [d for d in os.listdir(SCORE_DIR) if d.startswith('point_')]
    point_dirs.sort()  # 按字典序处理（非必须，但更清晰）

    print(f"检测到 {len(point_dirs)} 个 point_x 文件夹")

    # 3. 遍历每个 point_x 文件夹，写入对应的 prompt
    for folder_name in point_dirs:
        try:
            idx_str = folder_name.split('_')[1]
            idx = int(idx_str)

            if idx >= len(prompts):
                print(f"[警告] 索引 {idx} 超出 JSON 范围（最大索引: {len(prompts) - 1}），跳过 {folder_name}")
                continue

            prompt_text = prompts[idx]
            target_dir = os.path.join(SCORE_DIR, folder_name)
            output_file = os.path.join(target_dir, "prompt.txt")

            # 写入 prompt.txt
            with open(output_file, 'w', encoding='utf-8') as f_out:
                f_out.write(prompt_text + '\n')

            print(f"[成功] 已保存 prompt 到 {output_file}")

        except (ValueError, IndexError):
            print(f"[跳过] 无效文件夹名: {folder_name}")

    print("✅ 所有 prompt.txt 文件已生成！")

if __name__ == "__main__":
    main()