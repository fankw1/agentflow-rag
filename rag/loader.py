"""
文档加载模块

支持：
- txt
- md
- pdf
"""

import os

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader
)


def load_documents(file_path: str):

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    if file_path.endswith(".txt"):

        loader = TextLoader(
            file_path,
            encoding="utf-8"
        )

    elif file_path.endswith(".md"):

        loader = TextLoader(
            file_path,
            encoding="utf-8"
        )

    elif file_path.endswith(".pdf"):

        loader = PyPDFLoader(
            file_path
        )

    else:

        raise ValueError(
            "Unsupported file format"
        )

    documents = loader.load()

    return documents