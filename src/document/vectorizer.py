import os
import warnings
# 关闭LangChain弃用警告（可选，优先修复导入路径）
from langchain_core._api.deprecation import LangChainDeprecationWarning

warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from src.config.config import logger, config
# 修正导入路径：使用langchain-huggingface包的新类
from langchain_huggingface import HuggingFaceEmbeddings


class DocumentVectorizer:
    """文档向量化与向量库管理（适配国内环境+本地模型）"""

    def __init__(self):
        # 补全缺失的变量初始化
        self.vector_db_path = config.VECTOR_DB_PATH  # 从配置文件读取向量库路径
        self.vector_db = None

        # 配置国内镜像（解决HuggingFace访问超时）
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        # 初始化嵌入模型（优先本地路径，避免联网）
        model_name = "BAAI/bge-large-zh-v1.5"
        # 本地模型路径（需手动下载模型到该目录）
        local_model_path = os.path.join(config.PROJECT_ROOT, "models", "BAAI/bge-large-zh-v1.5")

        if os.path.exists(local_model_path):
            # 加载本地模型（无网络依赖）
            self.embeddings = HuggingFaceEmbeddings(
                model_name=local_model_path,  # 本地路径
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )
            logger.info(f"加载本地嵌入模型：{local_model_path}")
        else:
            # 从国内镜像下载（备选方案）
            self.embeddings = HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )
            logger.info(f"从HF镜像加载模型：{model_name}")

    def load_or_create_vector_db(self, documents: list[Document] = None):
        """加载现有向量库或创建新的向量库"""
        try:
            # 如果向量库已存在，加载
            if os.path.exists(self.vector_db_path) and not documents:
                self.vector_db = FAISS.load_local(
                    self.vector_db_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                logger.info(f"成功加载现有向量库：{self.vector_db_path}")
            # 如果有新文档，创建/更新向量库
            elif documents:
                if os.path.exists(self.vector_db_path):
                    # 加载现有库并添加新文档
                    self.vector_db = FAISS.load_local(
                        self.vector_db_path,
                        self.embeddings,
                        allow_dangerous_deserialization=True
                    )
                    self.vector_db.add_documents(documents)
                    logger.info("向现有向量库添加新文档")
                else:
                    # 创建新的向量库
                    self.vector_db = FAISS.from_documents(documents, self.embeddings)
                    logger.info("创建新的向量库")

                # 保存向量库
                self.vector_db.save_local(self.vector_db_path)
                logger.info(f"向量库已保存到：{self.vector_db_path}")
            else:
                logger.warning("向量库不存在且无新文档，无法初始化")

            return self.vector_db
        except Exception as e:
            logger.error(f"向量库操作失败：{str(e)}")
            return None

    def get_retriever(self, k: int = 3):
        """获取检索器"""
        if not self.vector_db:
            self.load_or_create_vector_db()

        if self.vector_db:
            return self.vector_db.as_retriever(
                search_kwargs={"k": k},
                search_type="similarity"
            )
        else:
            logger.error("向量库未初始化，无法创建检索器")
            return None


if __name__ == '__main__':
    # 修正变量名拼写错误：vertoeizer → vectorizer
    vectorizer = DocumentVectorizer()
    vectorizer.load_or_create_vector_db()