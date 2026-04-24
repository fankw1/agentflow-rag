from rag.retriever import search_docs


def retriever_agent(question: str):

    docs = search_docs(
        question,
        k=3
    )

    return docs