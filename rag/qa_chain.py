from rag.retriever import search_docs
from agents.llm import call_llm


def build_context(docs: list[dict]) -> str:
    context_parts = []

    for i, doc in enumerate(docs):
        context_parts.append(
            f"【资料{i + 1}】\n{doc['content']}"
        )

    return "\n\n".join(context_parts)


def rag_answer(question: str) -> dict:
    docs = search_docs(question, k=3)

    context = build_context(docs)

    prompt = f"""
你是一个专业的知识库问答助手。

请严格基于下面的知识库资料回答用户问题。
如果资料中没有相关信息，请回答：知识库中没有找到相关信息，不要编造。

知识库资料：
{context}

用户问题：
{question}

请用中文回答。
"""

    answer = call_llm(
        prompt=prompt,
        temperature=0.2,
        max_tokens=500
    )

    return {
        "question": question,
        "answer": answer,
        "sources": docs
    }