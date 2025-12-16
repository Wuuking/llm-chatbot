from src.document.vectorizer import DocumentVectorizer
from src.config.config import logger


class Retriever:
    """向量检索器"""

    def __init__(self):
        self.vectorizer = DocumentVectorizer()
        self.retriever = None

    def get_retriever(self, k: int = 3):
        """获取检索器实例"""
        if not self.retriever:
            self.retriever = self.vectorizer.get_retriever(k=k)
        return self.retriever

    def retrieve(self, query: str, k: int = 3):
        """执行检索"""
        try:
            retriever = self.get_retriever(k=k)
            if not retriever:
                raise ValueError("检索器未初始化")

            # 执行相似性检索
            docs = retriever.invoke(query)
            logger.info(f"检索完成，找到{len(docs)}个相关文档片段")

            # 返回文档内容和元数据
            results = []
            for doc in docs:
                results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "similarity_score": doc.metadata.get("score", 0.0)  # 相似度分数
                })
            return results
        except Exception as e:
            logger.error(f"检索失败：{str(e)}")
            return []