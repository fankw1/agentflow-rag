from rag.loader import load_documents
from rag.splitter import split_documents
from rag.vector_store import build_vector_store, reset_vector_store


if __name__ == "__main__":
    file_path = "examples/sample.txt"

    print("1. 清空旧向量库")
    reset_vector_store()

    print("2. 加载文档")
    documents = load_documents(file_path)
    print("文档数量：", len(documents))

    print("3. 切分文档")
    chunks = split_documents(documents)
    print("chunk 数量：", len(chunks))

    print("4. 构建向量库")
    build_vector_store(chunks)

    print("向量库构建完成")