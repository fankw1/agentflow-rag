from agents.llm import call_llm


def query_rewrite_agent(question: str) -> str:
    prompt = f"""
你是一个知识库检索优化 Agent。

请将用户问题改写成更适合向量数据库检索的完整问题。

要求：
1. 保留用户原始意图
2. 补全省略的主体
3. 如果问题涉及 Token、权限、用户、委托、认证、IAM，请补充“华为云 IAM API”
4. 只输出改写后的问题，不要解释

用户问题：
{question}
"""

    try:
        result = call_llm(
            prompt=prompt,
            temperature=0.1,
            max_tokens=200
        )

        rewritten = result.strip()

        if rewritten:
            return rewritten

        return question

    except Exception:
        return question