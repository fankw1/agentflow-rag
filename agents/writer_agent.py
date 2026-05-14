from agents.llm import call_llm


def writer_agent(
    question: str,
    context: str = "",
    history: str = "",
    user_memory: str = ""
):
    """
    回答生成 Agent

    支持：
    1. RAG 知识库回答
    2. 多轮历史对话
    3. 长期用户记忆
    4. 普通闲聊兜底
    """

    history = history or ""
    context = context or ""
    user_memory = user_memory or ""

    if context:
        prompt = f"""
你是一个专业知识库问答助手。

请结合历史对话和用户长期记忆理解用户当前问题，
并严格基于知识库资料进行回答。

历史对话：
{history}

用户长期记忆：
{user_memory}

知识库资料：
{context}

用户当前问题：
{question}

回答要求：
1. 优先结合历史对话理解代词、追问、省略问题
2. 可以结合用户长期记忆理解用户背景、偏好和上下文
3. 必须基于知识库资料回答专业知识问题
4. 不要编造知识库中没有的信息
5. 如果知识库资料不足，请说明“知识库中未找到足够信息支持完整回答”
6. 使用清晰的 Markdown 格式输出
"""
    else:
        prompt = f"""
你是一个友好的 AI 助手。

请结合历史对话和用户长期记忆自然回答用户问题。

历史对话：
{history}

用户长期记忆：
{user_memory}

用户当前问题：
{question}

回答要求：
1. 使用中文回答
2. 如果用户是在追问上一轮内容，请结合历史对话回答
3. 如果用户问题涉及个人偏好、项目、身份、长期背景，可以参考用户长期记忆回答
4. 如果历史对话和长期记忆中都没有相关上下文，就按普通问题回答
5. 表达简洁清晰
"""

    answer = call_llm(
        prompt=prompt,
        temperature=0.2,
        max_tokens=1000
    )

    return answer