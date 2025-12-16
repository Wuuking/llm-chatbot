
from langsmith import Client
from src.config.config import logger, config


def init_langsmith():
    """初始化LangSmith"""
    try:
        # 验证环境变量
        if not config.LANGCHAIN_API_KEY:
            raise ValueError("未配置LangSmith API Key")

        # 初始化LangSmith客户端
        client = Client(
            api_key=config.LANGCHAIN_API_KEY,
            api_url=config.LANGCHAIN_ENDPOINT
        )

        # 测试连接
        client.list_projects()
        logger.info("LangSmith初始化成功")
        return client
    except Exception as e:
        logger.error(f"LangSmith初始化失败：{str(e)}")
        return None


# 上报自定义指标
def log_custom_metrics(run_id: str, metrics: dict):
    """上报自定义指标到LangSmith"""
    try:
        client = init_langsmith()
        if client:
            client.update_run(
                run_id=run_id,
                metrics=metrics
            )
            logger.info(f"成功上报自定义指标：{metrics}")
    except Exception as e:
        logger.error(f"上报指标失败：{str(e)}")

