from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config.config import logger, config


class TextSplitter:
    """文本分段器"""

    def __init__(
            self,
            chunk_size: int = config.CHUNK_SIZE,
            chunk_overlap: int = config.CHUNK_OVERLAP
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "，", "、", " ", ""],
            length_function=len
        )

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """对文档列表进行分段"""
        try:
            split_docs = self.splitter.split_documents(documents)
            logger.info(f"文本分段完成，原始文档数：{len(documents)}，分段后文档数：{len(split_docs)}")
            return split_docs
        except Exception as e:
            logger.error(f"文本分段失败：{str(e)}")
            return []