
# AgentFlow-RAG 🚀

一个基于 **LangGraph + RAG + Multi-Agent + Tool-use** 的智能知识助手系统。

支持：

- 多 Agent 协作
- RAG 知识库问答
- Tool 调用（计算器）
- Memory 多轮对话
- Reviewer 自动优化回答
- FastAPI API 服务

---

# ✨ 项目特性

- 🔹 Multi-Agent 架构（Planner / Retriever / Writer / Reviewer）
- 🔹 RAG 检索增强生成
- 🔹 Tool-use 工具调用能力
- 🔹 Memory 多轮对话能力
- 🔹 LangGraph 工作流管理
- 🔹 Chroma 向量数据库
- 🔹 DashScope Embedding 支持
- 🔹 FastAPI API 服务

---

# 🏗️ 系统架构

User Question  
        ↓  
FastAPI  
        ↓  
LangGraph Workflow  

Planner Agent  
        ↓  
 ┌──────────────┐  
 │              │  
Tool        Retriever  
 │              ↓  
 │          Writer  
 │              ↓  
 └────────→ Reviewer  
                ↓  
          Final Answer  

---

# 📂 项目结构

```
agentflow-rag/

api/
├── app.py

agents/
├── planner_agent.py
├── retriever_agent.py
├── writer_agent.py
├── reviewer_agent.py
├── tool_agent.py
├── llm.py

rag/
├── loader.py
├── splitter.py
├── embeddings.py
├── retriever.py
├── qa_chain.py
├── vector_store.py

graph/
├── rag_graph.py

memory/
├── conversation_memory.py

tools/
├── calculator_tool.py

services/
├── agent_service.py

schemas/
├── chat.py

config/
├── logger.py
├── settings.py

examples/
├── sample.txt

test/
├── test_graph.py
├── test_graph_tool.py
├── test_build_vector_store.py

main.py
README.md
requirements.txt
.env.example
```

---

# 🚀 快速启动

## 1️⃣ 克隆项目

```bash
git clone https://gitee.com/你的用户名/agentflow-rag.git

cd agentflow-rag
```

---

## 2️⃣ 安装依赖

```bash
pip install -r requirements.txt
```

---

## 3️⃣ 配置环境变量

创建 `.env` 文件：

```env
DASHSCOPE_API_KEY=your_api_key_here

EMBEDDING_MODEL=text-embedding-v4

CHROMA_DB_DIR=chroma_db
```

---

## 4️⃣ 构建向量数据库

```bash
python test/test_build_vector_store.py
```

---

## 5️⃣ 启动服务

```bash
uvicorn api.app:app --reload
```

访问：

```
http://127.0.0.1:8000/docs
```

---

# 📡 API 示例

## POST `/agent/run`

请求：

```json
{
  "question": "AI Agent 有哪些核心模块？"
}
```

返回：

```json
{
  "question": "...",
  "decision": "retrieve",
  "answer": "...",
  "sources": [...]
}
```

---

# 🧠 支持能力

## 1️、RAG 知识库问答

示例：

```
AI Agent 有哪些核心模块？
```

系统自动：

```
检索知识库 → 生成回答
```

---

## 2️、Tool 调用

示例：

```
2 + 3 * 10 等于多少？
```

系统自动：

```
调用 calculator_tool
```

---

## 3️、Multi-Agent Workflow

包含：

- Planner
- Retriever
- Writer
- Reviewer
- Tool

---

# 🔧 技术栈

- Python 3.10+
- LangGraph
- FastAPI
- Chroma
- DashScope
- LangChain
- Tenacity

---

# 📈 未来优化方向

- Web UI（Streamlit）
- 多 Tool 支持（Search / SQL）
- 长期 Memory（数据库）
- 多 Agent 协同优化
- 异步执行优化

---

# 📜 License

Apache License
