import os

# ==============================================================================
# LLM 配置 (分解, 反思, 变异)
# ==============================================================================
# 你可以通过环境变量或直接在此处设置。
LLM_API_KEY = os.getenv("LLM_API_KEY", "YOUR_API_KEY_HERE")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1/chat/completions")
LLM_MODEL = "gpt4o"
LLM_API_TYPE = "openai" # "openai" or "azure"
LLM_API_VERSION = "2025-08-07" # Required for Azure

# ==============================================================================
# VLM / 图像生成配置
# ==============================================================================
VLM_API_KEY = os.getenv("VLM_API_KEY", "YOUR_API_KEY_HERE")
VLM_BASE_URL = os.getenv("VLM_BASE_URL", "https://api.openai.com/v1/images/generations")
VLM_EDIT_BASE_URL = os.getenv(
    "VLM_EDIT_BASE_URL",
    VLM_BASE_URL.replace("images/generations", "images/edits")
)
VLM_MODEL = "gpt-image-1-mini" # 或其他支持的模型
VLM_QUALITY = "medium" # "low", "medium", "high", or "auto"
VLM_IMAGE_TOKEN_COST = 1000 # 自定义每张图片的 Token 消耗

# ==============================================================================
# 评估配置 (T2I-CompBench)
# ==============================================================================
# T2I-CompBench 仓库根目录路径
# T2I-CompBench 仓库根目录路径
T2I_COMPBENCH_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../T2I-CompBench-main"))

# 2D Spatial Evaluation Complexity
# Set to True for complex spatial relationships (uses dependency parsing)
SPATIAL_COMPLEX = True
# Set to True to use Batch PSM-LLM evaluation (faster, less strict)
USE_BATCH_EVAL = True

# ==============================================================================
# 演化参数
# ==============================================================================
POPULATION_SIZE = 5  # N: 每代提示词组的数量
PARENTS_SIZE = 2     # M: 选择用于交叉的优秀父代数量
MAX_GENERATIONS = 3  # 演化轮数

# 设置为 True 以在没有实际 API 调用的情况下运行 (用于测试逻辑)
MOCK_MODE = os.getenv("MOCK_MODE", "false").lower() == "true"

# ==============================================================================
# 日志与文件路径配置
# ==============================================================================
OUTPUT_BASE_DIR = os.path.join(os.path.dirname(__file__), "output")
EVOLUTION_IMAGES_DIR = os.path.join(OUTPUT_BASE_DIR, "evolution_images")
FINAL_IMAGES_DIR = os.path.join(OUTPUT_BASE_DIR, "final_images")
LOG_FILE = os.path.join(OUTPUT_BASE_DIR, "evolution_log.json")
REFLECTION_FILE = os.path.join(OUTPUT_BASE_DIR, "reflection_history.json")

# 确保目录存在
os.makedirs(EVOLUTION_IMAGES_DIR, exist_ok=True)
os.makedirs(FINAL_IMAGES_DIR, exist_ok=True)
