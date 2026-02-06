# 演化提示词系统 - 使用指南

## 1. 系统概述
本系统通过语义维度的演化来优化图像生成提示词。它支持单条 Prompt 运行和批量数据集处理，集成了 LLM（用于分解、反思、变异）、VLM（用于生成图像）和 T2I-CompBench（用于评估）。

## 2. 快速开始

### 2.1 环境准备
1.  **安装依赖**：
    系统依赖于 `T2I-CompBench` 的环境。请确保安装了以下库：
    ```bash
    pip install numpy torch spacy matplotlib requests pillow
    python -m spacy download en_core_web_sm
    ```
    *注意：请根据您的硬件环境（CUDA/MPS）安装对应版本的 PyTorch。*

2.  **配置 API**：
    打开 `ArtisanEvo/config.py`，配置以下项（或使用环境变量）：
    - `LLM_API_KEY`, `LLM_BASE_URL`: 用于 GPT-4 或兼容模型。
    - `VLM_API_KEY`, `VLM_BASE_URL`: 用于 DALL-E 3 或兼容模型。
    - `VLM_QUALITY`: 图片质量 (默认 "standard")。
    - `VLM_IMAGE_TOKEN_COST`: 自定义每张图片的 Token 消耗 (默认 1000)。
    - `MOCK_MODE`: 设置为 `True` 以启用模拟模式（不调用真实 API），默认为 `False`（真实运行）。

### 2.2 运行方式

#### 方式一：批量处理数据集（推荐）
这是处理大规模实验的主要方式。

1.  **准备数据**：
    在项目根目录下创建 `dataset/` 文件夹。
    *   **JSON 格式 (推荐)**：使用键值对的 JSON 文件，键为 Prompt。该格式支持 centralized pipeline，使得 evaluation 脚本也能读取到同样的 prompt decomposition。
        *   示例：`dataset/prompt_decompositions.json`
    *   **TXT 格式**：每行一个 Prompt。
        *   示例：`dataset/my_prompts.txt`

2.  **运行脚本**：
    进入 `ArtisanEvo` 目录并运行 `run.py`：
    ```bash
    cd ArtisanEvo
    python3 run.py --runs 3 --dataset prompt_decompositions.json
    ```
    *   `--runs N`: 指定每个数据集重复运行 N 次（默认为 1）。
    *   `--dataset filename`: 指定运行 dataset 目录下的特定文件（支持 .json 或 .txt）。如果不指定，将运行目录下所有 .txt 和 .json 文件。

#### 方式二：单条 Prompt 调试
用于快速测试单条 Prompt 的演化效果。

```bash
cd ArtisanEvo
python3 main.py --prompt "A futuristic city with flying cars"
```

## 3. 目录结构与文件说明

项目根目录 `/Volumes/frontsea/code/Reinf_t2i/` 下的主要结构如下：

```text
Reinf_t2i/
├── dataset/                  # [用户创建] 存放输入数据集 (.txt 或 .json)
│   ├── prompt_decompositions.json # Centralized dataset with decompositions
│   └── test.txt              # 示例数据集文件
├── ArtisanEvo/               # 核心代码目录
│   ├── config.py             # 全局配置文件 (API key, 路径, 参数)
│   ├── main.py               # 单次运行入口脚本
│   ├── manager.py            # 演化管理器 (核心逻辑, 调度各模块)
│   ├── run.py                # 批量运行入口脚本 (处理 dataset, 多次运行)
│   ├── workflow.md           # 系统执行流程文档
│   ├── llm/                  # LLM 交互模块
│   │   ├── client.py         # 通用 LLM 客户端 (含 Mock 支持)
│   │   ├── decomposer.py     # 语义分解器 (Prompt -> Dimensions)
│   │   ├── reflector.py      # 反思器 (分析性能, 指导变异)
│   │   └── mutator.py        # 变异器 (根据反思修改维度)
│   ├── vlm/                  # VLM 交互模块
│   │   └── generator.py      # 图像生成器 (Prompt -> Image)
│   ├── evaluation/           # 评估模块
│   │   └── evaluator.py      # T2I-CompBench 集成封装
│   ├── evolution/            # 遗传算法算子
│   │   └── operators.py      # 交叉算子实现
│   └── output/               # [自动生成] 输出结果目录
│       └── {dataset_name}/   # 按数据集名称分类
│           ├── summary.json  # 该数据集的运行汇总 (Prompt, 得分, 路径)
│           └── run_{id}/     # 第 N 次运行的结果
│               └── prompt_{id}/
│                   ├── evolution_log.json      # 详细演化日志 (Token, 模型, 过程)
│                   ├── reflection_history.json # 反思历史记录
│                   ├── evolution_images/       # 演化过程中生成的所有图片
│                   └── final_images/           # 最终最优图片
└── T2I-CompBench-main/       # 外部评估框架代码
```

## 4. 输出文件详解

### 4.1 `summary.json`
位于 `output/{dataset_name}/run_{id}/` 下，汇总了该次运行中所有 Prompt 的最终结果。
- `initial_prompt`: 原始输入。
- `final_prompt`: 演化后的最佳 Prompt。
- `fitness`: 最终适应度分数。
- `final_image_path`: 最终图片的路径。
- `total_llm_tokens`: 演化过程 LLM 总 Token 消耗。
- `total_vlm_tokens`: 演化过程 VLM 总 Token 消耗。

### 4.2 `evolution_log.json`
位于每个 Prompt 的输出目录下，记录了每一代、每一个体的详细信息。
- `generation`: 代数。
- `prompt`: 具体的语义维度内容。
- `source`: 生成来源 (initialization, crossover, mutation, elitism)。
- `token_usage`: 该次操作消耗的 Token 数。
- `image_path`: 对应的图片路径。
- `metrics`: 该个体的详细评测指标得分。
- `fitness`: 该个体的适应度分数。

### 4.3 `reflection_history.json`
记录了每一代 LLM 产生的反思内容，供后续变异参考。


---

## 5. 重要说明

### 5.1 评估机制说明
本系统的评估模块（基于 T2I-CompBench）**仅对实际生成的图像进行评估**。
- 如果在批量演化过程中，由于某种原因某些个体的图像未能生成，评估脚本会自动忽略这些缺失的图像。
- 最终的“平均分”是基于**实际存在的图像数量**计算的，而不是基于预期生成的图像总数。
- 这意味着在系统运行初期或部分运行时，您看到的平均分可能仅代表当前已生成图像的表现。

### 5.2 新增指标：PSM (Precision Semantic Match)
为了弥补传统指标（如 VQA、CLIP Score）在细粒度语义对齐方面的不足，我们引入了 **PSM (Precision Semantic Match)** 指标。
- **原理**：利用多模态大模型（如 GPT-4V, GPT-4o）作为评测器，将生成的图像与原始 Prompt 进行逐维度的精准比对。
- **优势**：
    1.  **细粒度**：能够区分并独立评估颜色、形状、数量、空间关系等不同维度的错误。
    2.  **解释性**：不仅通过分数（0-100），还能给出具体的评价理由，指出图像哪里画错了。
    3.  **鲁棒性**：对同义词、复杂句式和隐含语义有更好的理解能力，比基于规则或浅层特征的模型更接近人类判断。
- **配置**：需在 `config.py` 中配置有效的 `LLM_API_KEY` 以启用此高级评估功能。

---

**提示**：在正式运行前，建议先保持 `MOCK_MODE = True` 运行一次 `run.py`，确保文件路径和目录权限配置正确。
```bash
python ArtisanEvo/summarize_results.py --target_dir ArtisanEvo/output/complexdata_part_01
```