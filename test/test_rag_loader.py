from rag.loader import load_documents
from rag.splitter import split_documents


if __name__ == "__main__":

    file_path = "examples/sample.txt"

    documents = load_documents(file_path)

    chunks = split_documents(documents)

    print("chunk 数量：", len(chunks))

    print("\n===== 所有 chunk =====\n")

    for i, chunk in enumerate(chunks):

        print(f"\n--- chunk {i} ---\n")

        print(chunk.page_content[:200])