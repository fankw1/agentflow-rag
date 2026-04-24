import os
from typing import List

import chromadb
from dotenv import load_dotenv
from langchain_core.documents import Document

from rag.embeddings import get_embeddings

load_dotenv()

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# 向量库存储路径（固定在项目根目录）
CHROMA_DB_DIR = os.path.join(
    BASE_DIR,
    os.getenv("CHROMA_DB_DIR", "chroma_db")
)
CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME",
    "agentflow_docs"
)


def get_collection():
    """
    获取 Chroma Collection
    """
    client = chromadb.PersistentClient(
        path=CHROMA_DB_DIR
    )

    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def build_vector_store(chunks: List[Document]):
    """
    将切分后的 chunks 写入 Chroma
    """
    collection = get_collection()

    documents = [
        chunk.page_content
        for chunk in chunks
    ]

    embeddings = get_embeddings(documents)

    ids = [
        f"chunk_{i}"
        for i in range(len(chunks))
    ]

    metadatas = []

    for i, chunk in enumerate(chunks):
        metadata = dict(chunk.metadata or {})
        metadata["chunk_idx"] = i
        metadatas.append(metadata)

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return collection


def reset_vector_store():
    """
    清空当前 Collection，测试阶段很好用
    """
    client = chromadb.PersistentClient(
        path=CHROMA_DB_DIR
    )

    try:
        client.delete_collection(
            name=CHROMA_COLLECTION_NAME
        )
    except Exception:
        pass

    return get_collection()