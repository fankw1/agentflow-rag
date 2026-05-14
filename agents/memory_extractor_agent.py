import json

from agents.llm import call_llm


def extract_memory(question: str) -> dict:
    """
    从用户输入中判断是否需要保存长期记忆
    """

    prompt = f"""
你是一个长期记忆提取 Agent。

判断用户这句话是否包含值得长期保存的信息。

适合保存的信息：
- 用户身份
- 用户负责的项目
- 用户偏好
- 用户常用技术
- 用户长期目标

不适合保存：
- 普通问题
- 临时闲聊
- 一次性请求

用户输入：
{question}

请严格输出 JSON，不要解释：

{{
  "should_save": true/false,
  "memory": "需要保存的记忆内容",
  "memory_type": "profile/preference/project/skill/other",
  "importance": 1-5
}}
"""

    try:
        result = call_llm(
            prompt=prompt,
            temperature=0,
            max_tokens=300
        )

        data = json.loads(result.strip())

        return {
            "should_save": bool(data.get("should_save")),
            "memory": data.get("memory", ""),
            "memory_type": data.get("memory_type", "other"),
            "importance": int(data.get("importance", 1))
        }

    except Exception:
        return {
            "should_save": False,
            "memory": "",
            "memory_type": "other",
            "importance": 1
        }