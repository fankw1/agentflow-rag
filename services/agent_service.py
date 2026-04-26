from graph.rag_graph import build_graph


graph = build_graph()


def format_sources(docs):
    """
    把 Document 对象转成 JSON 可序列化
    """

    sources = []

    for doc in docs or []:

        if isinstance(doc, dict):
            sources.append(doc)

        else:
            sources.append({
                "content": getattr(doc, "content", ""),
                "distance": getattr(doc, "distance", None),
                "metadata": getattr(doc, "metadata", {})
            })

    return sources


def run_agent(question: str):

    result = graph.invoke({
        "question": question
    })

    final_answer = (
        result.get("reviewed_answer")
        or result.get("answer")
        or ""
    )

    docs = result.get("docs", [])

    return {
        "question": question,
        "decision": result.get("decision"),
        "answer": final_answer,
        "sources": format_sources(docs)
    }