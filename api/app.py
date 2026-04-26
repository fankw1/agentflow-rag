import os
import shutil

from fastapi import FastAPI, HTTPException, File, UploadFile
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware

from rag.qa_chain import rag_answer
from rag.qa_chain import rag_answer_with_memory
from memory.conversation_memory import clear_history
from schemas.chat import ChatRequest, ChatResponse
from config.logger import logger
from services.agent_service import run_agent

from rag.loader import load_documents
from rag.splitter import split_documents
from rag.vector_store import build_vector_store, get_collection

app = FastAPI(
    title="AgentFlow-RAG",
    version="0.1.0",
    description="基于 LangGraph 的多 Agent RAG 智能知识助手"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    question: str


class RagRequest(BaseModel):
    question: str

class RagMemoryRequest(BaseModel):
    question: str
    session_id: str
class AgentRequest(BaseModel):
    question: str

@app.get("/")
def root():
    return {"message": "AgentFlow-RAG running"}


@app.get("/health")
def health():
    return {"status": "ok"}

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
@app.post("/agent/run")
def agent_run(req: AgentRequest):
    try:
        logger.info(f"/agent/run 收到问题: {req.question}")
        result = run_agent(req.question)
        logger.info(f"/agent/run 执行成功: decision={result.get('decision')}")
        return result
    except Exception as e:
        logger.error(f"/agent/run 接口异常: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/knowledge/upload")
def upload_knowledge(file: UploadFile = File(...)):
    try:
        os.makedirs("uploads", exist_ok=True)

        file_path = os.path.join(
            "uploads",
            file.filename
        )

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(
                file.file,
                buffer
            )

        documents = load_documents(file_path)
        chunks = split_documents(documents)
        build_vector_store(chunks)

        return {
            "message": "知识库上传并构建成功",
            "filename": file.filename,
            "chunks": len(chunks)
        }

    except Exception as e:
        logger.error(f"/knowledge/upload 接口异常: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/knowledge/list")
def list_knowledge():
    try:
        collection = get_collection()

        data = collection.get(
            include=["metadatas"]
        )

        files = {}

        for meta in data.get("metadatas", []):
            if not meta:
                continue

            source = meta.get("source", "unknown")

            # 兼容 Windows 路径和 Linux 路径
            filename = os.path.basename(
                str(source).replace("\\", "/")
            )

            if filename not in files:
                files[filename] = {
                    "filename": filename,
                    "source": source,
                    "chunks": 0
                }

            files[filename]["chunks"] += 1

        return {
            "files": list(files.values()),
            "count": len(files)
        }

    except Exception as e:
        logger.exception("/knowledge/list 接口异常")
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
@app.delete("/knowledge/delete")
def delete_knowledge(source: str):
    """
    删除指定文件对应的知识库
    """

    try:
        collection = get_collection()

        data = collection.get(
            include=["metadatas"]
        )

        ids = data.get("ids", [])
        metadatas = data.get("metadatas", [])

        ids_to_delete = []

        for i, meta in enumerate(metadatas):

            if not meta:
                continue

            raw_source = meta.get("source", "")

            filename = os.path.basename(
                str(raw_source).replace("\\", "/")
            )

            if filename == source:
                ids_to_delete.append(ids[i])

        if ids_to_delete:

            collection.delete(
                ids=ids_to_delete
            )

        return {
            "message": f"{source} 删除成功",
            "deleted_chunks": len(ids_to_delete)
        }

    except Exception as e:
        logger.exception("/knowledge/delete 接口异常")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )