from rag.qa_chain import rag_answer


if __name__ == "__main__":
    question = "AI Agent 有哪些核心模块？"

    result = rag_answer(question)

    print("\n===== 问题 =====")
    print(result["question"])

    print("\n===== 回答 =====")
    print(result["answer"])

    print("\n===== 引用资料 =====")
    for i, source in enumerate(result["sources"]):
        print(f"\n--- 来源 {i + 1} ---")
        print("距离：", source["distance"])
        print("内容：", source["content"][:300])