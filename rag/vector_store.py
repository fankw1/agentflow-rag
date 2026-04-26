import os
import uuid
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


def build_vector_store(
    chunks: List[Document],
    batch_size: int = 10,
    source_name: str | None = None
):
    """
    将切分后的 chunks 分批写入 Chroma。

    Args:
        chunks: 文档切分后的 chunk
        batch_size: 每批写入数量，DashScope text-embedding-v4 单批最多 10 条
        source_name: 文件名，例如 iam.pdf，用于后续列表展示和删除
    """

    collection = get_collection()

    total_written = 0

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        documents = []
        metadatas = []

        for i, chunk in enumerate(batch):

            content = chunk.page_content

            if not content or not content.strip():
                continue

            documents.append(content)

            metadata = dict(chunk.metadata or {})

            metadata["chunk_idx"] = start + i

            # 优先使用上传接口传入的文件名
            if source_name:
                metadata["source"] = source_name
            else:
                # 如果 loader 自带 source 路径，就取文件名
                raw_source = metadata.get("source", "unknown")
                metadata["source"] = os.path.basename(str(raw_source))

            metadatas.append(metadata)

        if not documents:
            continue

        embeddings = get_embeddings(documents)

        ids = [
            f"chunk_{uuid.uuid4().hex}"
            for _ in documents
        ]

        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        total_written += len(documents)

        print(
            f"已写入向量：{total_written}/{len(chunks)}"
        )

    return {
        "collection": collection,
        "written": total_written
    }


def list_knowledge_sources():
    """
    获取当前知识库中的文件来源列表
    """

    collection = get_collection()

    data = collection.get(
        include=["metadatas"]
    )

    sources = {}

    ids = data.get("ids", [])
    metadatas = data.get("metadatas", [])

    for idx, metadata in enumerate(metadatas):

        if not metadata:
            continue

        source = metadata.get("source", "unknown")

        if source not in sources:
            sources[source] = {
                "source": source,
                "chunks": 0
            }

        sources[source]["chunks"] += 1

    return list(sources.values())


def delete_knowledge_by_source(source: str):
    """
    根据 source 文件名删除知识库中的相关向量
    """

    collection = get_collection()

    data = collection.get(
        include=["metadatas"]
    )

    ids = data.get("ids", [])
    metadatas = data.get("metadatas", [])

    ids_to_delete = []

    for idx, metadata in enumerate(metadatas):

        if not metadata:
            continue

        if metadata.get("source") == source:
            ids_to_delete.append(ids[idx])

    if ids_to_delete:
        collection.delete(
            ids=ids_to_delete
        )

    return {
        "source": source,
        "deleted": len(ids_to_delete)
    }


def get_knowledge_stats():
    """
    获取知识库统计信息
    """

    collection = get_collection()

    data = collection.get(
        include=["metadatas"]
    )

    metadatas = data.get("metadatas", [])

    sources = set()

    for metadata in metadatas:

        if metadata and metadata.get("source"):
            sources.add(metadata["source"])

    return {
        "total_chunks": len(metadatas),
        "total_sources": len(sources),
        "sources": list(sources)
    }


def reset_vector_store():
    """
    清空当前 Collection，测试阶段很好用。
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