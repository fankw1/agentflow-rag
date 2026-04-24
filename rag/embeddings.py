import os
from typing import List

import dashscope
from dashscope import TextEmbedding
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

DASHSCOPE_API_KEY = os.getenv("OPENAI_API_KEY_TY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL_TY", "text-embedding-v4")

if not DASHSCOPE_API_KEY:
    raise ValueError("DASHSCOPE_API_KEY not found in .env file")

dashscope.api_key = DASHSCOPE_API_KEY


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10)
)
def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    调用 DashScope text-embedding-v4 获取文本向量
    """
    if not texts:
        return []

    response = TextEmbedding.call(
        model=EMBEDDING_MODEL,
        input=texts
    )

    if response.status_code == 200:
        return [
            item["embedding"]
            for item in response.output["embeddings"]
        ]

    raise RuntimeError(
        f"Embedding API 调用失败: {response.message}"
    )