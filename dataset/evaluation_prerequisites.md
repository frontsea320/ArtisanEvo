# T2I-CompBench 评估指标与数据集构建指南

本文档详细记录了 codebase 中各个评估指标（`eval_all.py` 调用的各个子模块）的评估逻辑与前置条件。为了确保你生成的数据集能够被所有指标有效评估，请严格遵守以下约束。

## 1. 评估指标详述

### 1.1 属性绑定 (Attribute Binding / BLIP-VQA)
*   **对应脚本**: `BLIPvqa_eval/BLIP_vqa.py`
*   **评估逻辑**: 使用 Spacy 对 Prompt 进行名词短语（Noun Chunk）提取，然后构建问答对（例如 "Is there a {noun}?" 或询问颜色/形状等）使用 BLIP 模型进行 VQA 评分。
*   **前置条件**:
    *   Prompt 中必须包含能够被 Spacy 识别的有效**名词短语 (Noun Phrases)**。
    *   **忽略列表**: 代码会忽略以下名词短语：`['top', 'the side', 'the left', 'the right']`。请避免仅使用这些词作为主体。
    *   **建议**: Prompt 应包含清晰的 "形容词+名词" 结构（如 "red bird", "square table"），以便模型进行属性绑定测试。

### 1.2 2D 空间关系 (2D Spatial Relations)
*   **对应脚本**: `UniDet_eval/2D_spatial_eval.py`
*   **评估逻辑**: 检测 Prompt 中的特定介词关键词，识别介词前后的两个物体，检测它们的 2D Bounding Box 并计算其相对位置关系得分。
*   **前置条件**:
    *   **必须包含关键词**: Prompt 中**必须**包含以下介词短语之一，否则得分为 0：
        *   `on side of`
        *   `next to`
        *   `near`
        *   `on the left of`
        *   `on the right of`
        *   `on the bottom of`
        *   `on the top of`
        *   `on top of`
    *   **物体识别**: 脚本默认提取介词前后的名词作为目标物体（`obj1` 和 `obj2`）。如果是复杂句式（`--complex True`），逻辑会更复杂，建议保持句式简单，如 `A [obj1] is [preposition] A [obj2]`.

### 1.3 3D 空间关系 (3D Spatial Relations)
*   **对应脚本**: `UniDet_eval/3D_spatial_eval.py`
*   **评估逻辑**: 结合 2D 物体检测和**深度图 (Depth Map)** 来判断前后的遮挡或纵深关系。
*   **前置条件**:
    *   **必须包含关键词**: Prompt 中**必须**包含以下介词短语之一，否则得分为 0：
        *   `in front of`
        *   `behind`
        *   `hidden`
    *   **深度依赖**: 评估过程依赖深度估计模型，因此物体在视觉上必须有明显的深度差异。

### 1.4 数量感知 (Numeracy)
*   **对应脚本**: `UniDet_eval/numeracy_eval.py`
*   **评估逻辑**: 使用 `word2number` 库将英文数字词转换为数字，并检测图像中对应物体的数量。
*   **前置条件**:
    *   **数字词**: Prompt 中必须包含以下数字词之一：
        *   `a`, `an`, `one`, `two`, `three`, `four`, `five`, `six`, `seven`, `eight`
    *   **物体词典限制**: 代码依赖 `../examples/dataset/new_objects.txt` 文件来验证物体名称（单复数形式）。生成的 Prompt 中的物体名称最好包含在该列表中，或者是非常通用的常见名词。
    *   **句式**: 推荐结构为 `[number] [object]` (如 "three dogs") 或 `[number] [adjective] [object]`。

### 1.5 语义一致性 (CLIP Similarity)
*   **对应脚本**: `CLIPScore_eval/CLIP_similarity.py`
*   **评估逻辑**: 计算图像 Embedding 和文本 Prompt Embedding 的余弦相似度。
*   **前置条件**:
    *   无特殊关键词限制。
    *   但在 `complex` 模式下，代码会移除 Prompt 中的形容词（Adjectives）再进行编码，以以此侧重评估非属性类的语义。

### 1.6 综合指标 (3-in-1 Metric)
*   **对应脚本**: `3_in_1_eval/3_in_1.py`
*   **评估逻辑**: 加权融合上述指标。
*   **前置条件**:
    *   依赖 `dataset_file` (JSON) 中的元数据。
    *   JSON 中若包含 `"spatial-relations"` 字段且不为 "none"，则归类为 Spatial 类 Prompt。
    *   JSON 中若包含 `"Non-spatial-relations"` 字段且不为 "none"，则归类为 Action/Complex 类 Prompt。
    *   为了获得完整的 3-in-1 分数，建议在构建 Dataset JSON 时明确填写这些字段。

### 1.7 综合生成质量评估 (Precision Semantic Match / PSM-LLM)
*   **对应脚本**: `MLLM_eval/PSM_LLM_eval.py`
*   **评估逻辑**: 将 Prompt 分解为多个维度（颜色、形状、纹理、空间关系等），分别询问 MLLM (如 GPT-5, GPT-4o) 图像是否符合描述。旨在更公平全面地评估指令遵循能力与生成质量（Precision Semantic Match）。
*   **前置条件**:
    *   **必须提供分解文件**: 必须提供一个 `json` 文件（如 `prompt_decompositions.json`），其中包含 Prompt 的结构化分解信息。
    *   **Json 结构要求**: 针对每个 Prompt，Json 中必须包含以下 Key（如果对应维度不存在则填 "none" 或 null）：
        *   `object`
        *   `color`
        *   `shape`
        *   `texture`
        *   `numeracy`
        *   `spatial-relations`
        *   `Non-spatial-relations`

---

## 2. 数据集构建 CheckList

为了生成一个能被完美评估的数据集，你需要：

1.  **Prompt 设计**:
    *   确保包含 **2D 介词** (`next to`, `on the left of` 等) 以触发 2D 评估。
    *   确保包含 **3D 介词** (`in front of`, `behind`) 以触发 3D 评估。
    *   确保包含 **数字词** (`two`, `three`) 以触发数量评估。
    *   确保物体是常见名词，且最好有明显的形容词修饰（触发 VQA 属性评估）。

    *示例 Prompt*: "Three red apples in front of a blue book." 
    *   *Three* -> Numeracy
    *   *red apples, blue book* -> Attribute (BLIP-VQA)
    *   *in front of* -> 3D Spatial
    *   (缺 2D 介词，可能需要混合生成或在一个 Prompt 中结合，但通常 benchmark 会将 Prompt 分类。如果想在一个 Prompt 测所有，需要很长的句子，建议分类生成)。

2.  **JSON 元数据**:
    *   为每个 Prompt 生成对应的 JSON 条目，格式如下：
    ```json
    {
        "Three red apples in front of a blue book": {
            "object": ["apples", "book"],
            "color": ["red", "blue"],
            "shape": ["none"],
            "texture": ["none"],
            "numeracy": "three apples",
            "spatial-relations": "apples in front of book",
            "Non-spatial-relations": "none"
        }
    }
    ```
    *   `eval_all.py` 会读取这个 JSON 来驱动 MLLM 评估和 3-in-1 评估。

3.  **文件名命名**:
    *   代码中大量逻辑依赖文件名，格式通常为 `{prompt_text}_{id}.png`。
    *   如果 Prompt 很长，代码可能会截断或查找不匹配，建议保持 Prompt 长度适中，或者确保文件名中的 Prompt 前缀能唯一索引到 JSON 中的 Key。
