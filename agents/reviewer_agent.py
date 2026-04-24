from agents.llm import call_llm

def reviewer_agent(
    question: str,
    answer: str,
    context: str
):
    prompt = f"""
你是一个答案审校 Agent。

你的任务是基于知识库资料，检查并优化回答。

用户问题：
{question}

知识库资料：
{context}

原始回答：
{answer}

请完成：
1. 检查回答是否基于知识库
2. 修正不准确或不清晰的内容
3. 优化表达结构
4. 不要编造知识库中没有的信息

请输出优化后的最终回答。
"""

    return call_llm(
        prompt=prompt,
        temperature=0.2,
        max_tokens=1000
    )