import time
from langgraph.graph import StateGraph, END
from src.config.config import logger,config
from src.document.loader import DocumentLoader
from src.document.splitter import TextSplitter
from src.document.vectorizer import DocumentVectorizer
from src.chat.chain import ChatChain
from src.chat.memory import get_session_history, add_message_to_history
from src.observability.langsmith_my import init_langsmith, log_custom_metrics


# 定义图的状态
class GraphState:
    def __init__(
            self,
            session_id: str,
            question: str,
            history: list = None,
            context: list = None,
            answer: str = None,
            similarity_score: float = 0.0,
            response_time: float = 0.0
    ):
        self.session_id = session_id
        self.question = question
        self.history = history or []
        self.context = context or []
        self.answer = answer
        self.similarity_score = similarity_score
        self.response_time = response_time


# 初始化组件
init_langsmith()
document_loader = DocumentLoader()
text_splitter = TextSplitter()
vectorizer = DocumentVectorizer()
chat_chain = ChatChain()


# 步骤1：加载和处理文档（初始化时执行）并构建向量
def load_and_process_documents():
    """加载并处理文档"""
    logger.info("开始加载和处理文档")
    # 加载所有文档
    docs = document_loader.load_all_files()
    if not docs:
        logger.warning("未加载到任何文档")
        return

    # 文本分段
    split_docs = text_splitter.split_documents(docs)
    if not split_docs:
        logger.warning("文本分段后无内容")
        return

    # 向量化并创建向量库
    vectorizer.load_or_create_vector_db(split_docs)
    logger.info("文档处理完成")


# 步骤2：检索相关文档
def retrieve_documents(state: GraphState) -> GraphState:
    """检索相关文档"""
    start_time = time.time()
    logger.info(f"开始检索：{state.question}")

    # 执行检索
    from src.retrieval.retriever import Retriever
    retriever = Retriever()
    results = retriever.retrieve(state.question)

    # 提取上下文和相似度分数
    context = [r["content"] for r in results]
    similarity_scores = [r.get("similarity_score", 0.0) for r in results]
    avg_score = sum(similarity_scores) / len(similarity_scores) if similarity_scores else 0.0

    # 更新状态
    state.context = context
    state.similarity_score = avg_score
    state.response_time += time.time() - start_time

    logger.info(f"检索完成，平均相似度：{avg_score:.4f}")
    return state


# 步骤3：生成回答
def generate_answer(state: GraphState) -> GraphState:
    """生成回答"""
    start_time = time.time()
    logger.info(f"开始生成回答：{state.question}")

    # 获取会话历史
    history = get_session_history(state.session_id).messages

    # 调用对话链生成回答
    answer = chat_chain.invoke(state.question, history)

    # 更新状态
    state.answer = answer
    state.response_time += time.time() - start_time

    # 保存到会话历史
    add_message_to_history(state.session_id, "user", state.question)
    add_message_to_history(state.session_id, "assistant", answer)

    logger.info(f"回答生成完成，总响应时间：{state.response_time:.2f}秒")
    return state


# 步骤4：上报指标到LangSmith
def report_metrics(state: GraphState) -> GraphState:
    """上报指标"""
    try:
        # 获取当前LangSmith run ID（自动注入）
        from langsmith.run_helpers import get_current_run
        current_run = get_current_run()
        if current_run:
            metrics = {
                "similarity_score": state.similarity_score,
                "response_time": state.response_time,
                "context_length": len(state.context) if state.context else 0
            }
            log_custom_metrics(current_run.id, metrics)
    except Exception as e:
        logger.error(f"上报指标失败：{str(e)}")
    return state


# 构建LangGraph
def build_graph():
    """构建LangGraph执行流程"""
    graph = StateGraph(GraphState)

    # 添加节点
    graph.add_node("retrieve", retrieve_documents)
    graph.add_node("generate", generate_answer)
    graph.add_node("report", report_metrics)

    # 添加边
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "report")
    graph.add_edge("report", END)

    # 设置入口点
    graph.set_entry_point("retrieve")

    # 编译图
    compiled_graph = graph.compile()
    logger.info("LangGraph编译完成")
    return compiled_graph


# 主对话函数
def chat(session_id: str, question: str) -> str:
    """对话主函数"""
    try:
        # 初始化图
        graph = build_graph()

        # 创建初始状态
        initial_state = GraphState(
            session_id=session_id,
            question=question
        )

        # 执行图
        result = graph.invoke(initial_state)

        # 返回回答
        return result.answer
    except Exception as e:
        logger.error(f"对话执行失败：{str(e)}")
        return f"对话失败：{str(e)}"


# 主程序入口
if __name__ == "__main__":
    # 初始化：加载和处理文档
    load_and_process_documents()

    # 交互式对话
    logger.info("聊天机器人已启动，输入'quit'退出")
    session_id = "default_session_001"

    while True:
        question = input("\n请输入你的问题：")
        if question.lower() == "quit":
            logger.info("退出聊天机器人")
            break

        if not question.strip():
            print("请输入有效的问题")
            continue

        # 执行对话
        answer = chat(session_id, question)
        print(f"\n回答：{answer}")