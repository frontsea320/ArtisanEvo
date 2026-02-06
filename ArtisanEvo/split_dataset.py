#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def split_indices(total, parts):
    base = total // parts
    remainder = total % parts
    sizes = [base + (1 if i < remainder else 0) for i in range(parts)]
    indices = []
    start = 0
    for size in sizes:
        end = start + size
        indices.append((start, end))
        start = end
    return indices


def split_data(data, parts):
    if isinstance(data, dict):
        items = list(data.items())
        chunks = []
        for start, end in split_indices(len(items), parts):
            chunk = dict(items[start:end])
            chunks.append(chunk)
        return chunks
    if isinstance(data, list):
        chunks = []
        for start, end in split_indices(len(data), parts):
            chunks.append(data[start:end])
        return chunks
    raise TypeError(f"Unsupported JSON root type: {type(data).__name__}")


def main():
    parser = argparse.ArgumentParser(description="Split a dataset JSON into multiple parts.")
    parser.add_argument("--input", type=str, default="complexdata.json", help="Input JSON filename in dataset/ directory")
    parser.add_argument("--parts", type=int, default=10, help="Number of splits to create")
    parser.add_argument("--prefix", type=str, default="complexdata_part", help="Output file prefix")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    dataset_dir = repo_root / "dataset"
    input_path = dataset_dir / args.input

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = split_data(data, args.parts)

    for i, chunk in enumerate(chunks):
        out_path = dataset_dir / f"{args.prefix}_{i:02d}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(chunk, f, indent=2)
        print(f"Wrote {out_path} ({len(chunk) if hasattr(chunk, '__len__') else 'n/a'} items)")


if __name__ == "__main__":
    main()
