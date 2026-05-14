import os
import shutil

from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.cors import CORSMiddleware

from rag.qa_chain import rag_answer
from rag.qa_chain import rag_answer_with_memory
from memory.conversation_memory import clear_history
from config.logger import logger
from services.agent_service import run_agent

from rag.loader import load_documents
from rag.splitter import split_documents
from rag.vector_store import build_vector_store, get_collection

from db.database import SessionLocal
from db.models import Document, AgentRun
from db.database import SessionLocal
from db.models import ConversationMessage
from sqlalchemy import func

from memory.user_memory import save_user_memory
from db.models import UserMemory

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

os.makedirs("uploads", exist_ok=True)

app.mount(
    "/uploads",
    StaticFiles(directory="uploads"),
    name="uploads"
)


class RagRequest(BaseModel):
    question: str


class RagMemoryRequest(BaseModel):
    question: str
    session_id: str

class AgentRequest(BaseModel):
    question: str
    source: str | None = None
    translate: bool = False
    session_id: str | None = None

class MemoryRequest(BaseModel):
    content: str
    user_id: str = "default"
    memory_type: str = "preference"
    importance: int = 1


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
        logger.exception("/rag/chat 接口异常")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rag/chat_memory")
def rag_chat_memory(req: RagMemoryRequest):
    try:
        result = rag_answer_with_memory(
            question=req.question,
            session_id=req.session_id
        )
        return result
    except Exception as e:
        logger.exception("/rag/chat_memory 接口异常")
        raise HTTPException(status_code=500, detail=str(e))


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

        result = run_agent(
            question=req.question,
            source=req.source,
            translate=req.translate,
            session_id=req.session_id
        )

        logger.info(
            f"/agent/run 执行成功: decision={result.get('decision')}"
        )

        return result

    except Exception as e:
        logger.exception("/agent/run 接口异常")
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

        result = build_vector_store(
            chunks,
            source_name=file.filename
        )

        written = result.get("written", len(chunks))

        db = SessionLocal()

        try:
            doc = Document(
                filename=file.filename,
                source=file_path,
                file_type=os.path.splitext(file.filename)[1].replace(".", ""),
                chunks=written,
                status="active"
            )

            db.add(doc)
            db.commit()
            db.refresh(doc)

            document_id = doc.id

        finally:
            db.close()

        return {
            "message": "知识库上传并构建成功",
            "document_id": document_id,
            "filename": file.filename,
            "chunks": len(chunks),
            "written": written
        }

    except Exception as e:
        logger.exception("/knowledge/upload 接口异常")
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
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/knowledge/delete")
def delete_knowledge(source: str):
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

        db = SessionLocal()

        try:
            docs = (
                db.query(Document)
                .filter(Document.filename == source)
                .filter(Document.status == "active")
                .all()
            )

            for doc in docs:
                doc.status = "deleted"

            db.commit()

        finally:
            db.close()

        return {
            "message": f"{source} 删除成功",
            "deleted_chunks": len(ids_to_delete)
        }

    except Exception as e:
        logger.exception("/knowledge/delete 接口异常")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/db/documents")
def list_db_documents():
    try:
        db = SessionLocal()

        try:
            docs = (
                db.query(Document)
                .order_by(Document.id.desc())
                .all()
            )

            return {
                "documents": [
                    {
                        "id": doc.id,
                        "filename": doc.filename,
                        "source": doc.source,
                        "file_type": doc.file_type,
                        "chunks": doc.chunks,
                        "status": doc.status,
                        "created_at": doc.created_at.isoformat()
                        if doc.created_at else None
                    }
                    for doc in docs
                ],
                "count": len(docs)
            }

        finally:
            db.close()

    except Exception as e:
        logger.exception("/db/documents 接口异常")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/db/agent-runs")
def list_agent_runs(limit: int = 20):
    try:
        db = SessionLocal()

        try:
            runs = (
                db.query(AgentRun)
                .order_by(AgentRun.id.desc())
                .limit(limit)
                .all()
            )

            return {
                "runs": [
                    {
                        "id": run.id,
                        "question": run.question,
                        "decision": run.decision,
                        "latency_ms": run.latency_ms,
                        "source_count": run.source_count,
                        "status": run.status,
                        "error_message": run.error_message,
                        "created_at": run.created_at.isoformat()
                        if run.created_at else None
                    }
                    for run in runs
                ],
                "count": len(runs)
            }

        finally:
            db.close()

    except Exception as e:
        logger.exception("/db/agent-runs 接口异常")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/db/metrics")
def db_metrics():
    try:
        db = SessionLocal()

        try:
            total_runs = db.query(AgentRun).count()

            success_runs = (
                db.query(AgentRun)
                .filter(AgentRun.status == "success")
                .count()
            )

            failed_runs = (
                db.query(AgentRun)
                .filter(AgentRun.status == "failed")
                .count()
            )

            active_docs = (
                db.query(Document)
                .filter(Document.status == "active")
                .count()
            )

            deleted_docs = (
                db.query(Document)
                .filter(Document.status == "deleted")
                .count()
            )

            runs = db.query(AgentRun).all()

            avg_latency = 0

            if runs:
                latencies = [
                    run.latency_ms
                    for run in runs
                    if run.latency_ms is not None
                ]

                if latencies:
                    avg_latency = round(
                        sum(latencies) / len(latencies),
                        2
                    )

            return {
                "total_runs": total_runs,
                "success_runs": success_runs,
                "failed_runs": failed_runs,
                "active_documents": active_docs,
                "deleted_documents": deleted_docs,
                "avg_latency_ms": avg_latency
            }

        finally:
            db.close()

    except Exception as e:
        logger.exception("/db/metrics 接口异常")
        raise HTTPException(status_code=500, detail=str(e))
@app.get("/chat/sessions")
def get_sessions():

    db = SessionLocal()

    try:
        rows = (
            db.query(
                ConversationMessage.session_id,
                func.min(
                    ConversationMessage.id
                ).label("first_id")
            )
            .group_by(
                ConversationMessage.session_id
            )
            .all()
        )

        sessions = []

        for row in rows:

            first_msg = (
                db.query(ConversationMessage)
                .filter(
                    ConversationMessage.id == row.first_id
                )
                .first()
            )

            title = "新会话"

            if first_msg:
                title = first_msg.content[:30]

            sessions.append({
                "session_id": row.session_id,
                "title": title
            })

        return sessions

    finally:
        db.close()


@app.get("/chat/history")
def get_history(session_id: str):
    db = SessionLocal()

    try:
        msgs = (
            db.query(ConversationMessage)
            .filter(
                ConversationMessage.session_id == session_id
            )
            .order_by(
                ConversationMessage.id.asc()
            )
            .all()
        )

        result = []

        for m in msgs:
            result.append({
                "role": m.role,
                "content": m.content
            })

        return result

    finally:
        db.close()

@app.post("/memory/user")
def add_user_memory(req: MemoryRequest):
    try:
        memory = save_user_memory(
            content=req.content,
            user_id=req.user_id,
            memory_type=req.memory_type,
            importance=req.importance
        )

        return {
            "message": "长期记忆保存成功",
            "id": memory.id,
            "content": memory.content
        }

    except Exception as e:
        logger.exception("/memory/user 接口异常")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/memory/user")
def list_user_memory(user_id: str = "default"):
    try:
        db = SessionLocal()

        try:
            memories = (
                db.query(UserMemory)
                .filter(UserMemory.user_id == user_id)
                .filter(UserMemory.status == "active")
                .order_by(UserMemory.importance.desc(), UserMemory.id.desc())
                .all()
            )

            return {
                "memories": [
                    {
                        "id": m.id,
                        "user_id": m.user_id,
                        "memory_type": m.memory_type,
                        "content": m.content,
                        "importance": m.importance,
                        "created_at": m.created_at.isoformat()
                        if m.created_at else None
                    }
                    for m in memories
                ],
                "count": len(memories)
            }

        finally:
            db.close()

    except Exception as e:
        logger.exception("/memory/user 查询异常")
        raise HTTPException(status_code=500, detail=str(e))