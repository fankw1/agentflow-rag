from graph.rag_graph import build_graph


if __name__ == "__main__":
    graph = build_graph()

    question = "AI Agent 有哪些核心模块？"

    result = graph.invoke({
        "question": question
    })

    print("\n===== Writer 原始回答 =====\n")
    print(result.get("answer"))

    print("\n===== Reviewer 优化后回答 =====\n")
    print(result.get("reviewed_answer"))