from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
openai_base_url = os.getenv("OPENAI_BASE_URL", "https://api.scnet.cn/api/llm/v1")
model_name = os.getenv("MODEL_NAME", "MiniMax-M2.5")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found in .env file")

client = OpenAI(
    api_key=api_key,
    base_url=openai_base_url,
    timeout=30
)


def call_llm(
    prompt: str,
    system_prompt: str = "你是一个专业的AI助手",
    temperature: float = 0.3,
    max_tokens: int = 200
) -> str:
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )

    return response.choices[0].message.content or ""