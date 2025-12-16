import os
from pathlib import Path
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader
)
from src.config.config import logger, config


class DocumentLoader:
    """文档加载器，支持PDF/Word/MD/TXT"""

    def __init__(self, docs_dir: str = config.DOCS_DIR):
        self.docs_dir = docs_dir
        # 支持的文件类型和对应的加载器
        self.loader_mapping = {
            ".pdf": PyPDFLoader,
            ".docx": Docx2txtLoader,
            ".md": UnstructuredMarkdownLoader,
            ".txt": TextLoader
        }

    def load_single_file(self, file_path: str):
        """加载单个文件"""
        try:
            file_ext = Path(file_path).suffix.lower()
            if file_ext not in self.loader_mapping:
                raise ValueError(f"不支持的文件类型：{file_ext}")

            # 特殊处理 .txt 文件：传入 encoding
            if file_ext == ".txt":
                loader = self.loader_mapping[file_ext](file_path, encoding="utf-8")
            else:
                loader = self.loader_mapping[file_ext](file_path)

            documents = loader.load()
            logger.info(f"成功加载文件：{file_path}，文档数量：{len(documents)}")
            return documents
        except Exception as e:
            logger.error(f"加载文件 {file_path} 失败：{str(e)}")
            return []

    def load_all_files(self):
        """加载目录下所有支持的文件"""
        all_documents = []
        if not os.path.exists(self.docs_dir):
            os.makedirs(self.docs_dir)
            logger.warning(f"文档目录不存在，已创建：{self.docs_dir}")
            return all_documents

        for file_name in os.listdir(self.docs_dir):
            file_path = os.path.join(self.docs_dir, file_name)
            if os.path.isfile(file_path):
                docs = self.load_single_file(file_path)
                all_documents.extend(docs)

        logger.info(f"总共加载文档数量：{len(all_documents)}")
        return all_documents