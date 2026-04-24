from agents.llm import call_llm

def planner_agent(question: str):
    prompt = f"""
你是一个任务规划 Agent。

你需要判断用户问题应该走哪一种处理流程。

可选流程：

1. TOOL
适合：数学计算、明确需要工具执行的任务。
例如：
- 2 + 3 * 10 等于多少？
- 计算 (100 - 20) / 4

2. RETRIEVE
适合：需要查询知识库的问题。
例如：
- AI Agent 有哪些核心模块？
- RAG 是什么？

3. CHAT
适合：普通聊天，不需要知识库和工具。

用户问题：
{question}

只能输出一个词：
TOOL 或 RETRIEVE 或 CHAT
"""

    result = call_llm(
        prompt=prompt,
        temperature=0,
        max_tokens=20
    )

    decision = result.strip().upper()

    if "TOOL" in decision:
        return "tool"

    if "RETRIEVE" in decision:
        return "retrieve"
    return "chat"