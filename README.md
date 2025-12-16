# LLM向量检索聊天机器人

基于LangChain、LangGraph、FAISS和本地Qwen-1.8B模型的文档问答聊天机器人，支持多格式文档解析、向量检索、多轮对话和LangSmith可观测性。

## 功能特性
1. **多格式文档支持**：PDF、Word(.docx)、Markdown(.md)、TXT
2. **向量检索**：基于FAISS的相似性检索
3. **多轮对话**：上下文管理与历史记录
4. **可观测性**：LangSmith跟踪调用链、响应时间、相似度分数
5. **本地部署**：基于Ollama的本地Qwen-1.8B模型，无需联网

## 环境要求
- Windows系统
- Python 3.11
- Ollama（已部署qwen:1.8b）
- PyCharm（可选）

## 安装步骤

### 1. 安装依赖管理工具uv
bash
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

### 2. 

