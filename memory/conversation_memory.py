"""
会话记忆管理
"""

from collections import defaultdict
from typing import List, Dict


# session_id -> 对话历史
memory_store = defaultdict(list)

# 最多保存多少条消息
MAX_HISTORY_MESSAGES = 10


def add_message(
    session_id: str,
    role: str,
    content: str
):
    """
    添加对话记录
    """

    if role not in ["user", "assistant", "system"]:
        raise ValueError("role must be one of: user, assistant, system")

    memory_store[session_id].append({
        "role": role,
        "content": content
    })

    # 限制历史长度，避免 Prompt 越来越长
    if len(memory_store[session_id]) > MAX_HISTORY_MESSAGES:
        memory_store[session_id] = memory_store[session_id][-MAX_HISTORY_MESSAGES:]


def get_history(
    session_id: str
) -> List[Dict[str, str]]:
    """
    获取历史对话
    """

    return memory_store.get(
        session_id,
        []
    )


def format_history(
    session_id: str,
    max_turns: int = 5
) -> str:
    """
    格式化历史对话

    max_turns 表示最多取多少条消息，不是几轮对话。
    """

    history = get_history(session_id)

    history = history[-max_turns:]

    formatted = ""

    for msg in history:

        role = msg["role"]
        content = msg["content"]

        if role == "user":
            formatted += f"用户: {content}\n"

        elif role == "assistant":
            formatted += f"助手: {content}\n"

        elif role == "system":
            formatted += f"系统: {content}\n"

    return formatted.strip()


def clear_history(
    session_id: str
):
    """
    清空指定会话历史
    """

    if session_id in memory_store:
        del memory_store[session_id]


def get_session_count() -> int:
    """
    获取当前会话数量
    """

    return len(memory_store)


def get_message_count(
    session_id: str
) -> int:
    """
    获取指定会话的消息数量
    """

    return len(memory_store.get(session_id, []))