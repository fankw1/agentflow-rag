import os
from typing import List

import dashscope
from dashscope import TextEmbedding
from dotenv import load_dotenv
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log
)

import logging

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

DASHSCOPE_API_KEY = os.getenv("OPENAI_API_KEY_TY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL_TY", "text-embedding-v4")

# 单个 chunk 最大字符数，防止 PDF 某些页太长导致 embedding 失败
MAX_TEXT_LENGTH = 3000

if not DASHSCOPE_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY_TY not found in .env file"
    )

dashscope.api_key = DASHSCOPE_API_KEY


def _clean_texts(texts: List[str]) -> List[str]:
    """
    清理文本：
    1. 去掉空文本
    2. 去掉纯空白
    3. 截断过长文本
    """

    cleaned = []

    for text in texts:
        if not text:
            continue

        text = text.strip()

        if not text:
            continue

        if len(text) > MAX_TEXT_LENGTH:
            text = text[:MAX_TEXT_LENGTH]

        cleaned.append(text)

    return cleaned


def _parse_dashscope_error(response) -> str:
    """
    解析 DashScope 返回的错误信息
    """

    status_code = getattr(response, "status_code", None)
    code = getattr(response, "code", None)
    message = getattr(response, "message", None)
    request_id = getattr(response, "request_id", None)

    return (
        f"status_code={status_code}, "
        f"code={code}, "
        f"message={message}, "
        f"request_id={request_id}"
    )


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(
        multiplier=1,
        min=2,
        max=10
    ),
    retry=retry_if_exception_type(RuntimeError),
    before_sleep=before_sleep_log(
        logger,
        logging.WARNING
    ),
    reraise=True
)
def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    调用 DashScope text-embedding-v4 获取文本向量。
    DashScope 单批最多 10 条，所以这里底层强制分批。
    """

    cleaned_texts = _clean_texts(texts)

    if not cleaned_texts:
        return []

    all_embeddings = []

    batch_size = 10

    for start in range(0, len(cleaned_texts), batch_size):
        batch = cleaned_texts[start:start + batch_size]

        logger.info(
            f"开始调用 Embedding，当前批次数量: {len(batch)}, "
            f"总数量: {len(cleaned_texts)}, "
            f"模型: {EMBEDDING_MODEL}"
        )

        response = TextEmbedding.call(
            model=EMBEDDING_MODEL,
            input=batch
        )

        if response.status_code != 200:
            error_detail = _parse_dashscope_error(response)

            raise RuntimeError(
                f"Embedding API 调用失败: {error_detail}"
            )

        embeddings = [
            item["embedding"]
            for item in response.output["embeddings"]
        ]

        if len(embeddings) != len(batch):
            raise RuntimeError(
                f"Embedding 返回数量异常: "
                f"input={len(batch)}, "
                f"output={len(embeddings)}"
            )

        all_embeddings.extend(embeddings)

    logger.info(
        f"Embedding 调用完成，返回向量总数: {len(all_embeddings)}"
    )

    return all_embeddings