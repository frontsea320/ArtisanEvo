# ArtisanEvo (Reinf_t2i)

**ArtisanEvo** 是一个基于语义维度演化的图像生成提示词（Prompt）优化系统。

本项目旨在通过强化学习（演化算法）与多模态大模型（LLM/VLM）的协同工作，自动提升提示词在图像生成任务中的指令遵循能力（Alignment）。系统集成了 **LLM**（用于分解、反思、变异）、**VLM**（用于生成图像）以及 **T2I-CompBench**（用于全方位评估）。

## 📖 核心架构 (System Architecture)

该系统遵循 “拆解 -> 生成 -> 评估 -> 反思 -> 演化” 的闭环逻辑。

该系统遵循 “拆解 -> 生成 -> 评估 -> 反思 -> 演化” 的闭环逻辑。

1.  **初始拆解 (Decomposition)**: 将原始 Prompt 拆解为多个语义维度（对象、颜色、形状等）。
2.  **图像生成 (Generation)**: 使用 VLM (如 DALL-E) 根据当前的维度组合生成图像。
3.  **多维评估 (Evaluation)**: 使用 T2I-CompBench 对图像进行全方位打分 (VQA, Spatial, PSM 等)。
4.  **反思 (Reflection)**: LLM 分析评估结果，生成改进策略。
5.  **演化 (Evolution)**: 通过交叉 (Crossover) 和变异 (Mutation) 生成更优的下一代 Prompt。

## 🚀 快速开始 (Quick Start)

### 1. 环境安装
本项目环境要求 Python 3.10+。

```bash
# 激活环境后安装依赖
pip install -r requirements.txt

# 下载必要的 Spacy 模型（用于语义拆解）
python -m spacy download en_core_web_sm
```

### 2. API 配置
项目依赖 Azure OpenAI 或 OpenAI 原生 API 进行 LLM 推理和图像生成。
请在环境变量中设置以下 Key（或在 `ArtisanEvo/config.py` 中修改）：

*   `OPENAI_API_KEY`: 您的 API 密钥 (LLM/Reflector)
*   `OPENAI_BASE_URL`: API 端点 (默认 `https://api.openai.com/v1`)
*   `VLM_API_KEY`: 图像生成模型 API 密钥
*   `VLM_BASE_URL`: 图像生成 API 端点

### 3. 如何运行

#### A. 批量演化 Prompt (Main Pipeline)
这是核心功能，用于对数据集中的 Prompt 进行自动演化。

```bash
cd ArtisanEvo

# 基本运行
python run.py --runs 3 --dataset prompt_decompositions.json

# 查看帮助
python run.py --help
```
*   `--dataset`: 指定数据集文件（支持 .json 或 .txt）。数据应放在 `dataset/` 目录下。

#### B. 单条 Prompt 调试
```bash
python ArtisanEvo/main.py --prompt "A futuristic city with flying cars"
```

#### C. 对比方法生成 (Benchmark Generation)
生成非演化方法的图像（如直接调用 DALL-E 3）用于基准对比。

```bash
cd other_method
python generate_images.py --dataset "../dataset/mini_test.json" --method "gpt-image-1-mini" --count 10
```

#### D. 运行评估 (Evaluation)
对生成的图像进行 T2I-CompBench 评估。

```bash
cd other_method
python evaluate_images.py --image_dir "outputs/gpt-image-1-mini" --dataset "../dataset/mini_test.json"
```

## 📂 项目结构 (Project Structure)

```text
Reinf_t2i/
├── ArtisanEvo/               # [核心] 演化算法代码
│   ├── config.py             # 配置中心
│   ├── manager.py            # 演化管理器
│   ├── llm/                  # 语义分解、反思、变异模块
│   └── vlm/                  # 图像生成模块
├── dataset/                  # 数据集存放目录
│   ├── prompt_decompositions.json # 推荐的 JSON 格式数据集
│   └── structure_dataset.py       # 将文本 Prompt 转为结构化 JSON 的工具
├── T2I-CompBench-main/       # [评估] T2I-CompBench 评估框架集成
│   ├── MLLM_eval/            # PSM (LLM-based) 评估代码
│   └── ...
├── other_method/             # [对比] 其他生成方法的脚本
└── requirements.txt          # Python 依赖列表
```

## 📊 评估指标说明
本项目使用 **T2I-CompBench** 体系，包含：
1.  **Attribute Binding**: 属性对齐 (VQA)
2.  **Spatial Relation**: 2D/3D 空间关系
3.  **Numeracy**: 数量计数
4.  **CLIP Score**: 语义相似度
5.  **PSM (Precision Semantic Match)**: **[特色]** 基于 GPT-4V/4o 的多维度细粒度语义匹配评分。

---
*For more details, please refer to internal documentation in `ArtisanEvo/README.md`.*
