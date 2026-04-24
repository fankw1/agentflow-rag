from agents.llm import call_llm


def writer_agent(
    question: str,
    context: str
):

    prompt = f"""
你是一个专业知识库问答助手。

知识库资料：
{context}

用户问题：
{question}

请基于知识库回答。
"""

    answer = call_llm(
        prompt=prompt,
        temperature=0.2,
        max_tokens=1000
    )

    return answer