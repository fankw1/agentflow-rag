from typing import List, Dict, Any

from rag.embeddings import get_embeddings
from rag.vector_store import get_collection


def search_docs(
    query: str,
    k: int = 3,
    source: str | None = None
) -> List[Dict[str, Any]]:
    """
    从 Chroma 向量库中检索相关文档

    Args:
        query: 用户问题或改写后的检索问题
        k: 返回数量
        source: 可选，指定文件名过滤

    Returns:
        docs: 文档片段列表
    """

    collection = get_collection()

    query_embedding = get_embeddings([query])

    query_kwargs = {
        "query_embeddings": query_embedding,
        "n_results": k,
        "include": [
            "documents",
            "distances",
            "metadatas"
        ]
    }

    if source:
        query_kwargs["where"] = {
            "source": source
        }

    results = collection.query(**query_kwargs)

    documents = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    docs = []

    for i, content in enumerate(documents):
        metadata = metadatas[i] if i < len(metadatas) else {}
        distance = distances[i] if i < len(distances) else None

        docs.append({
            "content": content,
            "distance": distance,
            "metadata": metadata or {}
        })

    return docs