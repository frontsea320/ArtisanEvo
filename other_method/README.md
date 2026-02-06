# Other Method Evaluation

This directory contains scripts to generate images using external APIs (e.g., OpenAI, Azure) and evaluate them using the ArtisanEvo T2I-CompBench suite.

## Scripts

### 1. Generate Images (`generate_images.py`)
Generates images from a given dataset using an API.

**Features:**
- **Resume Capability:** Automatically skips existing valid images. checks for 0-byte files (incomplete generations) and re-generates them.
- **Customizable:** specific count, model name, and dataset.

**Usage:**
```bash
python generate_images.py --dataset "../dataset/Structured Semantic Prompt.json" --method "gpt-image-1-mini" --count 100
```

### 2. Evaluate Images (`evaluate_images.py`)
Evaluates a directory of images using the standard 6 metrics from the ArtisanEvo pipeline.

**Metrics:**
- VQA (Attribute Binding)
- 2D Spatial
- 3D Spatial
- CLIP Similarity
- Numeracy
- PSM-LLM (Multi-modal LLM Eval)

**Usage:**
```bash
python evaluate_images.py --image_dir "outputs/gpt-image-1-mini" --dataset "../dataset/complexdata.json"
```

**Batch Evaluation (Recommended for faster PSM-LLM):**
```bash
python evaluate_images.py --image_dir "outputs/gpt-image-1-mini" --dataset "../dataset/complexdata.json" --batch
```

**Outputs:**
The script will generate two files in the `image_dir`:
- `evaluation_results.json`: Detailed scores for every image.
- `average_results.json`: Aggregated average scores for the entire batch.

## Directory Structure
```
other_method/
├── generate_images.py    # Generation script
├── evaluate_images.py    # Evaluation script
├── outputs/              # Default output directory
│   └── [method_name]/    # Images stored here
│       ├── image_00.png
│       ├── evaluation_results.json
│       └── average_results.json
└── README.md             # This file
```
