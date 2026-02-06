import os
import shutil

src_root = "output/tifa160/run_1"
dst_root = "DSG_final_images_tifa160"

os.makedirs(dst_root, exist_ok=True)

empty_prompts = []
duplicate_prompts = []

for prompt_dir in sorted(os.listdir(src_root)):
    prompt_path = os.path.join(src_root, prompt_dir)
    final_img_dir = os.path.join(prompt_path, "final_images")

    if not os.path.isdir(final_img_dir):
        continue

    images = [
        f for f in os.listdir(final_img_dir)
        if os.path.isfile(os.path.join(final_img_dir, f))
    ]

    # 情况 1：final_images 里没有图片
    if len(images) == 0:
        print(f"[EMPTY] {prompt_dir}")
        empty_prompts.append(prompt_dir)
        continue

    for fname in images:
        src = os.path.join(final_img_dir, fname)

        # 加 prompt 前缀，理论上已避免冲突
        dst_name = f"{prompt_dir}_{fname}"
        dst = os.path.join(dst_root, dst_name)

        # 情况 2：目标文件已存在（同名）
        if os.path.exists(dst):
            print(f"[DUPLICATE] {prompt_dir} -> {dst_name}")
            duplicate_prompts.append(prompt_dir)
            continue

        shutil.copy(src, dst)

print("\n====== Summary ======")
print(f"Empty final_images folders : {len(empty_prompts)}")
print(f"Duplicate image conflicts  : {len(set(duplicate_prompts))}")

if empty_prompts:
    print("\n[EMPTY PROMPTS]")
    for p in empty_prompts:
        print(" ", p)

if duplicate_prompts:
    print("\n[DUPLICATE PROMPTS]")
    for p in sorted(set(duplicate_prompts)):
        print(" ", p)

print("\n✅ Finished copying images to DSG_final_images")
