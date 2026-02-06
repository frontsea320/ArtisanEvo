import os
import json
import shutil

# 配置路径
DATASET_PATH = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/dataset/complexdata_part_00.json"
OUTPUT_BASE = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/ArtisanEvo/output/complexdata_part_00/run_1"
SCORE_BASE = "/gemini/space/yifq/zhaozy/sunyuyang/Reinf_t2i/score"


def main():
    # 读取 JSON 数据
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    prompts = list(data.keys())
    print(f"共检测到 {len(prompts)} 个 prompt")

    for idx, prompt in enumerate(prompts):
        # 构造源图片路径
        src_img_path = os.path.join(
            OUTPUT_BASE,
            f"prompt_{idx}",
            "final_images",
            "final_best.png"
        )

        # 构造目标目录和文件路径（文件名改为 1.png）
        target_dir = os.path.join(SCORE_BASE, f"point_{idx}")
        target_file = os.path.join(target_dir, "1.png")  # 👈 关键修改：带 .png 扩展名

        # 确保目标目录存在
        os.makedirs(target_dir, exist_ok=True)

        # 检查源文件是否存在
        if not os.path.exists(src_img_path):
            print(f"[警告] 源图片不存在: {src_img_path}")
            continue

        # 复制并重命名
        try:
            shutil.copy2(src_img_path, target_file)
            print(f"[成功] 复制 {src_img_path} -> {target_file}")
        except Exception as e:
            print(f"[错误] 复制失败 {src_img_path} -> {target_file}: {e}")

    print("✅ 所有图片处理完成！")


if __name__ == "__main__":
    main()