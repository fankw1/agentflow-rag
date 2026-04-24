from graph.rag_graph import build_graph


if __name__ == "__main__":
    graph = build_graph()

    questions = [
        "2 + 3 * 10 等于多少？",
        "计算 (100 - 20) / 4",
        "AI Agent 有哪些核心模块？"
    ]

    for question in questions:
        print("\n==============================")
        print("问题：", question)

        result = graph.invoke({
            "question": question
        })

        print("决策：", result.get("decision"))
        print("最终回答：")
        print(
            result.get("reviewed_answer")
            or result.get("answer")
        )