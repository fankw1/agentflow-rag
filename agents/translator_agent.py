from agents.llm import call_llm


def translate_to_english(text: str) -> str:
    """
    将中文翻译成英文
    """

    if not text:
        return ""

    prompt = f"""
你是一个专业翻译助手。

请把下面内容翻译成英文。

要求：

1. 保持专业术语准确
2. 保留 Markdown 格式
3. 不要解释
4. 直接输出英文

原文：

{text}
"""

    result = call_llm(
        prompt=prompt,
        temperature=0,
        max_tokens=1500
    )

    return result