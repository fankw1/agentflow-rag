from agents.llm import call_llm


def planner_agent(question: str):

    prompt = f"""
你是一个任务规划 Agent。

你的任务是判断用户问题是否需要查询知识库。

用户问题：
{question}

如果需要查询知识库，请输出：
RETRIEVE

如果只是普通聊天，请输出：
CHAT

只能输出一个词。
"""

    result = call_llm(
        prompt=prompt,
        temperature=0
    )

    decision = result.strip().upper()

    if "RETRIEVE" in decision:
        return "retrieve"

    return "chat"