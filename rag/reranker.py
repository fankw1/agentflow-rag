"""
轻量级 Reranker 模块

作用：
1. 对向量检索结果进行二次排序
2. 不调用 LLM，避免频繁请求导致连接失败
3. 综合使用向量距离 distance + 关键词匹配分数
"""


def keyword_score(question: str, content: str) -> float:
    """
    基于关键词的相关性评分
    """

    q = question.lower()
    c = content.lower()

    keywords = [
        # 通用 RAG / Agent
        "agent",
        "rag",
        "api",
        "接口",
        "文档",
        "参数",
        "请求",
        "返回",
        "示例",

        # 华为云 IAM
        "华为云",
        "iam",
        "token",
        "用户",
        "认证",
        "权限",
        "委托",
        "账号",
        "项目",
        "区域",
        "密码",
        "有效期",
        "endpoint",

        # Token 相关
        "x-auth-token",
        "x-subject-token",
        "keystone",
        "keystonecreateusertokenbypassword",
        "keystonecreateagencytoken",
    ]

    score = 0.0

    for keyword in keywords:
        kw = keyword.lower()

        # 用户问题和文档中都出现，说明高度相关
        if kw in q and kw in c:
            score += 2.0

        # 文档中出现关键词，也给少量分
        elif kw in c:
            score += 0.5

    return score


def distance_score(distance) -> float:
    """
    将向量距离转换为分数

    Chroma cosine distance 越小越相关。
    这里转换成：distance 越小，score 越大。
    """

    try:
        distance = float(distance)
    except Exception:
        distance = 1.0

    score = 1.0 - distance

    if score < 0:
        score = 0.0

    return score


def rerank_docs(
    question: str,
    docs: list[dict],
    top_k: int = 3
) -> list[dict]:
    """
    对检索结果进行轻量级重排序

    Args:
        question: 用户问题，建议传入 rewritten_question
        docs: retriever 返回的文档列表
        top_k: 返回前几个最相关文档

    Returns:
        重排序后的文档列表
    """

    if not docs:
        return []

    scored_docs = []

    for doc in docs:
        content = doc.get("content", "")
        distance = doc.get("distance", 1.0)

        k_score = keyword_score(
            question=question,
            content=content
        )

        v_score = distance_score(distance)

        final_score = k_score + v_score

        new_doc = dict(doc)
        new_doc["keyword_score"] = round(k_score, 4)
        new_doc["vector_score"] = round(v_score, 4)
        new_doc["rerank_score"] = round(final_score, 4)

        scored_docs.append(new_doc)

    scored_docs.sort(
        key=lambda x: x.get("rerank_score", 0),
        reverse=True
    )

    return scored_docs[:top_k]