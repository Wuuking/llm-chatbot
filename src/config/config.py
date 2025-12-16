import os
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger

# 加载环境变量
load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()


# 基础配置
class Config:
    # LangSmith
    LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "true")
    LANGCHAIN_ENDPOINT = os.getenv("LANGCHAIN_ENDPOINT")
    LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
    LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT")

    # Ollama
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
    LLM_MODEL = os.getenv("LLM_MODEL")
    EMBED_MODEL = "BAAI/bge-large-zh-v1.5"

    # 向量库
    VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH")
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))

    # 文档目录
    DOCS_DIR = str(PROJECT_ROOT / "data" / "docs")

    # 日志配置
    LOG_DIR = str(PROJECT_ROOT / "logs")
    LOG_LEVEL = "INFO"


# 初始化日志
def init_logger():
    if not os.path.exists(Config.LOG_DIR):
        os.makedirs(Config.LOG_DIR)

    logger.add(
        os.path.join(Config.LOG_DIR, "chatbot_{time:YYYY-MM-DD}.log"),
        rotation="50 MB",
        retention="7 days",
        compression="zip",
        level=Config.LOG_LEVEL,
        enqueue=True,
        mode="a"
    )
    return logger


# 初始化配置和日志
logger = init_logger()
config = Config()

if __name__ == '__main__':
    config