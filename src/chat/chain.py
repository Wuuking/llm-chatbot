from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from src.config.config import logger, config
from src.retrieval.retriever import Retriever


class ChatChain:
    """LLM对话链"""

    def __init__(self):
        # 初始化Ollama LLM
        self.llm = ChatOllama(
            base_url=config.OLLAMA_BASE_URL,
            model=config.LLM_MODEL,
            temperature=0.1  # 低温度保证回答准确性
        )
        # 初始化检索器
        self.retriever = Retriever().get_retriever()
        # 定义提示模板
        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """你是一个基于文档的问答助手，必须根据提供的参考文档回答问题。
                回答要求：
                1. 严格基于参考文档内容，不要编造信息；
                2. 回答中必须显式引用参考文档的原文段落，格式为【参考段落X：原文内容】；
                3. 如果参考文档中没有相关信息，明确说明"未找到相关参考内容"；
                4. 保持回答清晰、简洁、准确。

                参考文档：
                {context}"""
            ),
            MessagesPlaceholder(variable_name="history"),  # 上下文历史
            ("user", "{question}")
        ])
        # 构建对话链
        self.chain = self._build_chain()

    def _build_chain(self):
        """构建对话链"""

        def format_docs(docs):

            # doc是document的实例
            # doc = Document(
            #     page_content="LangChain是一个构建LLM应用的框架，支持RAG检索增强生成",  # 核心文本
            #     metadata={"source": "data/docs/langchain.txt", "page": 5}  # 元数据（可选）
            # )
            """格式化检索到的文档"""
            formatted = []
            for i, doc in enumerate(docs, 1):
                formatted.append(f"【参考段落{i}：{doc.page_content}】")
            return "\n".join(formatted)

        if not self.retriever:
            logger.error("检索器初始化失败，无法构建对话链")
            return None

        chain = (
                {
                    "context": self.retriever | format_docs,
                    ##  先retriever 出多个 document  ，在 format_docs 排序，流水线处理
                    "history": RunnablePassthrough(),
                    "question": RunnablePassthrough()
                }
                | self.prompt
                | self.llm
                | StrOutputParser()
        )
        logger.info("对话链构建完成")
        return chain

    def invoke(self, question: str, history: list = None):
        """调用对话链"""
        try:
            if not self.chain:
                raise ValueError("对话链未初始化")

            # 如果没有历史，使用空列表
            history = history or []
            # 调用链并返回结果
            response = self.chain.invoke({
                "question": question,
                "history": history
            })
            logger.info(f"成功生成回答，长度：{len(response)}")
            return response
        except Exception as e:
            logger.error(f"调用对话链失败：{str(e)}")
            return f"回答生成失败：{str(e)}"