from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from src.config.config import logger

# 存储会话历史（简单内存存储，生产环境可替换为数据库）
session_store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """获取会话历史"""
    if session_id not in session_store:
        session_store[session_id] = ChatMessageHistory()
        logger.info(f"创建新会话：{session_id}")
    return session_store[session_id]

def clear_session_history(session_id: str):
    """清空会话历史"""
    if session_id in session_store:
        session_store[session_id].clear()
        logger.info(f"清空会话历史：{session_id}")

def add_message_to_history(session_id: str, role: str, content: str):
    """添加消息到会话历史"""
    history = get_session_history(session_id)
    if role == "user":
        history.add_user_message(content)
    elif role == "assistant":
        history.add_ai_message(content)
    logger.debug(f"添加{role}消息到会话{session_id}")