import re

from tools.calculator_tool import calculator_tool


def extract_expression(question: str) -> str:
    """
    从用户问题中提取计算表达式
    """

    matches = re.findall(
        r"[0-9+\-*/().\s]+",
        question
    )

    expressions = [
        item.strip()
        for item in matches
        if item.strip()
    ]

    if not expressions:
        return ""

    return expressions[0]


def tool_agent(question: str) -> str:
    """
    工具 Agent
    当前支持：计算器
    """

    expression = extract_expression(question)

    if not expression:
        return "未识别到可计算的表达式。"

    result = calculator_tool(expression)

    return f"计算结果：{expression} = {result}"