import os

target_dir = os.path.join("outputs", "gpt-image-1")

if os.path.exists(target_dir):
    # Only count files, not directories
    files = [f for f in os.listdir(target_dir) if os.path.isfile(os.path.join(target_dir, f))]
    print(f"========================================")
    print(f"Directory: {target_dir}")
    print(f"Total files: {len(files)}")
    print(f"========================================")
else:
    print(f"Error: Directory '{target_dir}' does not exist.")
