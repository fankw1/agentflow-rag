from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agents.writer_agent import write_answer
from rag.qa_chain import rag_answer
from rag.qa_chain import rag_answer_with_memory
from memory.conversation_memory import clear_history
from schemas.chat import ChatRequest, ChatResponse
from config.logger import logger

app = FastAPI(
    title="AgentFlow-RAG",
    version="0.1.0",
    description="基于 LangGraph 的多 Agent RAG 智能知识助手"
)

class ChatRequest(BaseModel):
    question: str


class RagRequest(BaseModel):
    question: str

class RagMemoryRequest(BaseModel):

    question: str
    session_id: str

@app.get("/")
def root():
    return {"message": "AgentFlow-RAG running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        logger.info(f"收到问题: {req.question}")
        answer = write_answer(req.question)
        logger.info("回答生成成功")
        return ChatResponse(answer=answer)
    except Exception as e:
        logger.error(f"/chat 接口异常: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
@app.post("/rag/chat")
def rag_chat(req: RagRequest):
    try:
        result = rag_answer(req.question)
        return result
    except Exception as e:
        logger.error(f"/rag/chat 接口异常: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
@app.post("/rag/chat_memory")
def rag_chat_memory(
    req: RagMemoryRequest
):

    result = rag_answer_with_memory(
        question=req.question,
        session_id=req.session_id
    )
    return result

@app.delete("/memory/{session_id}")
def clear_memory(session_id: str):
    clear_history(session_id)
    return {
        "message": f"session {session_id} memory cleared"
    }