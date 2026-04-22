from agents.llm import call_llm


def write_answer(question: str) -> str:
    prompt = f"""
请用简洁、清晰的中文回答下面的问题：

{question}
"""
    return call_llm(prompt)