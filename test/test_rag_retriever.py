from rag.retriever import search_docs


if __name__ == "__main__":
    query = "AI Agent 有哪些核心模块？"

    results = search_docs(query, k=3)

    print("检索结果数量：", len(results))

    for i, item in enumerate(results):
        print(f"\n===== 结果 {i + 1} =====")
        print("距离：", item["distance"])
        print("元数据：", item["metadata"])
        print("内容：")
        print(item["content"])