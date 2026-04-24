from rag.retriever import search_docs
from agents.llm import call_llm

from memory.conversation_memory import (
    add_message,
    format_history
)


def build_context(docs):
    """
    构建 RAG 上下文
    """

    if not docs:
        return ""

    context_parts = []

    for i, doc in enumerate(docs):
        context_parts.append(
            f"【资料{i + 1}】\n{doc['content']}"
        )

    return "\n\n".join(context_parts)


def format_sources(docs):
    """
    格式化来源信息，方便 API 返回
    """

    sources = []

    for i, doc in enumerate(docs):
        sources.append({
            "index": i + 1,
            "content": doc.get("content", ""),
            "distance": doc.get("distance"),
            "metadata": doc.get("metadata", {})
        })

    return sources


# ==============================
# Day4：单轮 RAG
# ==============================

def rag_answer(question: str):
    """
    单轮 RAG 问答
    """

    docs = search_docs(question, k=3)

    context = build_context(docs)

    if not context:
        return {
            "question": question,
            "answer": "知识库中没有找到相关信息。",
            "sources": []
        }

    prompt = f"""
你是一个专业知识库问答助手。

请严格基于下面的知识库资料回答用户问题。
如果知识库资料中没有相关信息，请回答：知识库中没有找到相关信息，不要编造。

知识库资料：
{context}

用户问题：
{question}

回答要求：
1. 使用中文回答
2. 优先使用知识库中的信息
3. 回答结构清晰
4. 不要编造知识库中不存在的内容
"""

    answer = call_llm(
        prompt=prompt,
        temperature=0.2,
        max_tokens=1000
    )

    return {
        "question": question,
        "answer": answer,
        "sources": format_sources(docs)
    }


# ==============================
# Day5：带 Memory 的 RAG
# ==============================

def rag_answer_with_memory(
    question: str,
    session_id: str
):
    """
    多轮 RAG 问答
    """

    docs = search_docs(question, k=3)

    context = build_context(docs)

    history_text = format_history(
        session_id
    )

    if not context:
        answer = "知识库中没有找到相关信息。"

        add_message(session_id, "user", question)
        add_message(session_id, "assistant", answer)

        return {
            "question": question,
            "session_id": session_id,
            "answer": answer,
            "sources": []
        }

    prompt = f"""
你是一个专业知识库问答助手。

你需要结合历史对话理解用户当前问题，但最终回答必须基于知识库资料。

历史对话：
{history_text if history_text else "暂无历史对话"}

知识库资料：
{context}

用户当前问题：
{question}

回答要求：
1. 使用中文回答
2. 结合历史对话理解代词或上下文，例如“它”“上面这个”等
3. 必须基于知识库资料回答
4. 如果知识库资料中没有相关信息，请回答：知识库中没有找到相关信息
5. 不要编造知识库中不存在的内容
6. 回答结构尽量清晰
"""

    answer = call_llm(
        prompt=prompt,
        temperature=0.2,
        max_tokens=1000
    )

    # 写入 memory
    add_message(
        session_id,
        "user",
        question
    )

    add_message(
        session_id,
        "assistant",
        answer
    )

    return {
        "question": question,
        "session_id": session_id,
        "answer": answer,
        "sources": format_sources(docs)
    }