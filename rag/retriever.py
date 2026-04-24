from typing import List, Dict, Any

from rag.embeddings import get_embeddings
from rag.vector_store import get_collection


def search_docs(
    query: str,
    k: int = 3
) -> List[Dict[str, Any]]:
    """
    根据问题检索相关文档片段
    """
    collection = get_collection()

    query_embedding = get_embeddings([query])

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=k,
        include=[
            "documents",
            "distances",
            "metadatas"
        ]
    )

    docs = []

    for i, document in enumerate(results["documents"][0]):
        docs.append({
            "content": document,
            "distance": results["distances"][0][i],
            "metadata": results["metadatas"][0][i]
        })

    return docs