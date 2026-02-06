# 演化系统代码执行流程

本系统旨在通过语义维度的演化来提升大模型对图像生成指令的遵循能力。以下是系统的完整执行流程：

1.  **初始化阶段 (Initialization)**
    *   **输入**: 接收用户提供的原始 Prompt。
    *   **语义拆解 (Decomposition)**: 调用 LLM (`PromptDecomposer`) 对原始 Prompt 进行 $N$ 次语义拆解。
    *   **构建种群**: 将拆解得到的 $N$ 组维度（对象、颜色、形状、纹理、数量、空间关系、非空间关系）作为初始种群 (`PromptGroup`s)。

2.  **演化循环 (Evolution Loop)**
    系统将进行多轮演化（由 `MAX_GENERATIONS` 控制），每一代包含以下步骤：

    *   **A. 图像生成 (Image Generation)**
        *   遍历当前种群中的每一个 `PromptGroup`。
        *   调用 VLM (`ImageGenerator`)，将维度组合成 Prompt 并生成对应的图像。
        *   图像保存至本地目录。

    *   **B. 评估 (Evaluation)**
        *   调用评估模块 (`Evaluator`)，启动 `T2I-CompBench` 的 `eval_all.py` 脚本。
        *   对生成的所有图像进行多维度打分（VQA, Spatial, CLIP 等）。
        *   **计算适应度**: 将各项指标聚合为单一的适应度分数 (Fitness)，用于衡量指令遵循能力。

    *   **C. 反思 (Reflection)**
        *   调用反思模块 (`Reflector`)。
        *   **迭代式反思 (Iterative Refinement)**: 
            *   输入：上一轮的反思总结 (Previous Reflection) + 当前代种群的表现。
            *   处理：LLM 综合旧的反思与新的数据，验证假设，摒弃过时观点。
            *   **产出**: 生成单一的、综合性的反思信息，作为后续变异的唯一指导。

    *   **D. 选择 (Selection)**
        *   根据适应度对种群进行排序。
        *   保留适应度最高的 $M$ 个个体作为**优秀父代**。

    *   **E. 交叉与变异 (Crossover & Mutation)**
        *   **交叉 (Crossover)**:
            *   采用“最佳维度交叉”策略 (`Best Dimension Crossover`)。
            *   从优秀父代中，为每个语义维度（如颜色、形状）选择在该维度上表现最好的父代来源，拼装成**最优子代 (Crossover Child)**。
        *   **评估 1**: 立即生成 Crossover Child 的图像并进行评估。
        *   **变异 (Mutation)**:
            *   基于最新的综合反思信息，对 Crossover Child 进行定向变异，生成**变异子代 (Mutated Child)**。
        *   **评估 2**: 立即生成 Mutated Child 的图像并进行评估。
        *   **更新种群**: 将两个新子代加入种群，并裁剪掉表现最差的个体，保持种群规模恒定 (`POPULATION_SIZE`)。

3.  **收敛与输出 (Final Output)**
    *   当达到最大演化轮数后，演化结束。
    *   系统输出适应度最高的 `PromptGroup` 及其生成的图像，作为最终的优化结果。

---
## 最近更新与修复 (Recent Updates & Fixes)

1.  **配置修复**:
    *   修正 `config.py` 中 `VLM_QUALITY` 的值为 `"medium"` (原为不支持的 `"middle"`)。
    *   更新 `manager.py` 确保在调用 `generator.generate` 时正确传递 `quality` 参数。

2.  **Bug 修复**:
    *   修复 `manager.py` 中 `_process_individual` 方法对 `generator.generate` 返回值的解包错误 (`TypeError`)。现在正确处理 `(path, token_usage)` 元组。
    *   修复 `manager.py` 中 `image_paths` 字典在后续代次中未正确填充的问题。这导致评估脚本因找不到图像而失败 (`ValueError: num_samples=0`)。现在确保无论图像是新生成还是继承的，都会被加入评估列表。
    *   **评估优化**: 优化了 `manager.py` 的评估逻辑。现在会自动跳过已经拥有评估指标的图像（如从上一代继承的个体），仅对新生成的图像进行评估，节省计算资源。同时实现了正确的结果映射逻辑，确保评估结果准确对应到种群个体。
    *   **2D 空间评估配置**: 在 `config.py` 中新增 `SPATIAL_COMPLEX` 选项。默认为 `True`，启用针对复杂 Prompt 的依赖句法分析。
    *   **CLIP 评估配置**: `SPATIAL_COMPLEX` 同时优化 CLIP 评估，移除形容词干扰，专注核心名词匹配。
    *   **新增 PSM 指标**: 集成了基于多模态大模型的 Precision Semantic Match 评估，提供细粒度的语义对齐反馈。

3.  **功能增强**:
    *   **迭代式反思**: 实现了反思的迭代精炼机制。
        *   `Reflector.reflect`: 接收上一轮反思，生成包含历史智慧的新反思。
        *   `Mutator.mutate`: 仅使用最新的综合反思，不再拼接冗长的历史记录。
        *   `EvolutionManager`: 在演化循环中维护并传递反思状态。

---
*注：本流程严格遵循您在需求中描述的“拆解 -> 生成 -> 评估 -> 反思 -> 交叉 -> 变异”的闭环逻辑。*
