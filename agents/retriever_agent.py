from agents.llm import call_llm
from agents.query_rewrite_agent import query_rewrite_agent
from rag.reranker import rerank_docs
from rag.retriever import search_docs

def retriever_agent(
    question: str,
    source: str | None = None
):
    rewritten_question = query_rewrite_agent(question)

    print("原始问题：", question)
    print("改写问题：", rewritten_question)
    print("指定 source：", source)

    docs = search_docs(
        query=rewritten_question,
        k=5,
        source=source
    )

    if docs is None:
        docs = []

    print("检索结果数量：", len(docs))

    reranked_docs = rerank_docs(
        question=rewritten_question,
        docs=docs,
        top_k=3
    )

    if reranked_docs is None:
        reranked_docs = []

    print("重排后数量：", len(reranked_docs))

    return reranked_docs

def writer_agent(question: str, context: str = ""):
    if context:
        prompt = f"""
你是一个专业知识库问答助手。

知识库资料：
{context}

用户问题：
{question}

请基于知识库回答。
"""
    else:
        prompt = f"""
你是一个友好的 AI 助手。

用户问题：
{question}

请用中文自然回答。
"""

    return call_llm(
        prompt=prompt,
        temperature=0.3,
        max_tokens=800
    )