import re


def calculator_tool(expression: str) -> str:
    """
    简单计算工具
    只允许数字和基础运算符，避免 eval 安全风险
    """

    if not re.match(r"^[0-9+\-*/().\s]+$", expression):
        return "计算表达式不合法"

    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"计算错误: {str(e)}"