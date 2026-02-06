#!/usr/bin/env python3
import json
from pathlib import Path


def count_prompts(data):
    if isinstance(data, dict):
        return len(data)
    if isinstance(data, list):
        return len(data)
    raise TypeError(f"Unsupported JSON root type: {type(data).__name__}")


def main():
    repo_root = Path(__file__).resolve().parents[1]
    data_path = repo_root / "dataset" / "complexdata.json"
    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    total = count_prompts(data)
    print(f"prompt_count: {total}")


if __name__ == "__main__":
    main()
