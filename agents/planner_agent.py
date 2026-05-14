from agents.llm import call_llm


def planner_agent(question: str):
    """
    任务规划 Agent

    返回：
    - tool
    - retrieve
    - chat
    """

    q = question.lower().strip()

    # 0. 普通聊天
    chat_keywords = [
        "你好",
        "您好",
        "hello",
        "hi",
        "在吗",
        "你是谁",
        "介绍一下你",
        "你能做什么"
    ]

    if any(keyword in q for keyword in chat_keywords):
        return "chat"

    # 1. 知识库 / API 检索类问题：必须优先于 tool
    retrieve_keywords = [
        "ai agent",
        "agent",
        "rag",
        "知识库",
        "核心模块",
        "有哪些",
        "是什么",
        "原理",
        "模块",
        "组成",
        "流程",

        # 华为云 / IAM API 场景
        "华为云",
        "iam",
        "api",
        "接口",
        "token",
        "权限",
        "用户",
        "用户组",
        "项目",
        "委托",
        "认证",
        "ak",
        "sk",
        "账号",
        "区域",
        "请求路径",
        "请求参数",
        "返回结果",
        "添加",
        "创建",
        "删除",
        "查询",
        "修改",
        "绑定",
        "授权"
    ]

    if any(keyword in q for keyword in retrieve_keywords):
        return "retrieve"

    # 2. 工具类问题：计算
    tool_keywords = [
        "计算",
        "等于多少",
        "+",
        "-",
        "*",
        "/",
        "乘",
        "除",
        "加",
        "减"
    ]

    if any(keyword in question for keyword in tool_keywords):
        return "tool"

    # 3. 兜底：让 LLM 判断
    prompt = f"""
你是一个任务规划 Agent。

你需要判断用户问题应该走哪一种处理流程。

可选流程：

1. TOOL
适合：数学计算、明确需要工具执行的任务。

2. RETRIEVE
适合：需要查询知识库、文档、资料、API、接口的问题。
例如：
- AI Agent 有哪些核心模块？
- RAG 是什么？
- 华为云 IAM Token 怎么获取？
- 添加 IAM 用户到用户组
- 创建 IAM 用户使用哪个接口？

3. CHAT
适合：普通闲聊，不需要知识库和工具。

用户问题：
{question}

只能输出一个词：
TOOL 或 RETRIEVE 或 CHAT
"""

    try:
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

    except Exception:
        return "chat"