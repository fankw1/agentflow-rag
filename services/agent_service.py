import os
import time

from agents.translator_agent import translate_to_english
from agents.memory_extractor_agent import extract_memory
from graph.rag_graph import build_graph

from db.database import SessionLocal
from db.models import AgentRun

from memory.db_memory import load_history, save_message
from memory.user_memory import save_user_memory, load_user_memories


graph = build_graph()


def normalize_source(doc: dict) -> dict:
    """
    标准化单条 source，方便前端展示和打开 PDF 原文
    """

    metadata = doc.get("metadata", {}) or {}

    raw_source = metadata.get("source", "")
    normalized_path = str(raw_source).replace("\\", "/")
    filename = os.path.basename(normalized_path)

    page = metadata.get("page")
    page_label = metadata.get("page_label")

    page_no = page_label or page or 1

    source_url = ""

    if normalized_path.startswith("uploads/"):
        source_url = f"/{normalized_path}#page={page_no}"

    return {
        "content": doc.get("content", ""),
        "distance": doc.get("distance"),
        "keyword_score": doc.get("keyword_score"),
        "vector_score": doc.get("vector_score"),
        "rerank_score": doc.get("rerank_score"),
        "metadata": metadata,
        "filename": filename,
        "page": page,
        "page_label": page_label,
        "source_url": source_url
    }


def format_sources(docs):
    """
    把检索结果转成前端友好的 JSON 格式
    """

    sources = []

    for doc in docs or []:
        if isinstance(doc, dict):
            sources.append(
                normalize_source(doc)
            )
        else:
            source_doc = {
                "content": getattr(doc, "content", ""),
                "distance": getattr(doc, "distance", None),
                "metadata": getattr(doc, "metadata", {})
            }

            sources.append(
                normalize_source(source_doc)
            )

    return sources


def save_agent_run(
    question: str,
    decision: str | None,
    answer: str | None,
    latency_ms: float,
    source_count: int,
    status: str,
    error_message: str | None = None
):
    """
    保存 Agent 执行日志到 PostgreSQL
    """

    db = SessionLocal()

    try:
        agent_run = AgentRun(
            question=question,
            decision=decision,
            answer=answer,
            latency_ms=latency_ms,
            source_count=source_count,
            status=status,
            error_message=error_message
        )

        db.add(agent_run)
        db.commit()

    finally:
        db.close()


def auto_save_memory(question: str):
    """
    自动提取并保存长期记忆
    """

    try:
        memory_result = extract_memory(
            question
        )

        if (
            memory_result.get("should_save")
            and memory_result.get("memory")
        ):
            save_user_memory(
                content=memory_result["memory"],
                user_id="default",
                memory_type=memory_result.get(
                    "memory_type",
                    "other"
                ),
                importance=memory_result.get(
                    "importance",
                    1
                )
            )

    except Exception:
        # 记忆提取失败不影响主流程
        pass


def run_agent(
    question: str,
    source: str | None = None,
    translate: bool = False,
    session_id: str | None = None
):
    """
    运行完整 Multi-Agent 工作流，并记录执行日志。

    支持：
    1. 指定 source 检索
    2. 英文翻译
    3. session_id 多轮对话
    4. 自动长期记忆
    """

    start_time = time.time()

    try:
        history_text = ""

        if session_id:
            history_text = load_history(
                session_id=session_id
            )

        # 自动提取长期记忆
        auto_save_memory(
            question
        )

        # 读取长期记忆
        user_memory_text = load_user_memories(
            user_id="default"
        )

        result = graph.invoke({
            "question": question,
            "source": source,
            "history": history_text,
            "user_memory": user_memory_text
        })

        final_answer = (
            result.get("reviewed_answer")
            or result.get("answer")
            or ""
        )

        translated_answer = ""

        if translate:
            try:
                translated_answer = translate_to_english(
                    final_answer
                )
            except Exception:
                translated_answer = ""

        docs = result.get("docs", [])

        latency_ms = round(
            (time.time() - start_time) * 1000,
            2
        )

        sources = format_sources(docs)

        if session_id:
            save_message(
                session_id=session_id,
                role="user",
                content=question
            )

            save_message(
                session_id=session_id,
                role="assistant",
                content=final_answer
            )

        save_agent_run(
            question=question,
            decision=result.get("decision"),
            answer=final_answer,
            latency_ms=latency_ms,
            source_count=len(sources),
            status="success"
        )

        return {
            "question": question,
            "decision": result.get("decision"),
            "answer": final_answer,
            "answer_en": translated_answer,
            "latency_ms": latency_ms,
            "session_id": session_id,
            "sources": sources
        }

    except Exception as e:
        latency_ms = round(
            (time.time() - start_time) * 1000,
            2
        )

        save_agent_run(
            question=question,
            decision=None,
            answer=None,
            latency_ms=latency_ms,
            source_count=0,
            status="failed",
            error_message=str(e)
        )

        raise e