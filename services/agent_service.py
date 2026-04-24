from graph.rag_graph import build_graph

graph = build_graph()

def run_agent(question: str) -> dict:
    result = graph.invoke({
        "question": question
    })

    final_answer = (
        result.get("reviewed_answer")
        or result.get("answer")
        or ""
    )

    return {
        "question": question,
        "decision": result.get("decision"),
        "answer": final_answer,
        "sources": result.get("docs", [])
    }