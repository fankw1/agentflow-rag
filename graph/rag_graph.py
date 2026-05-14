from typing import TypedDict

from langgraph.graph import StateGraph

from agents.planner_agent import planner_agent
from agents.retriever_agent import retriever_agent
from agents.writer_agent import writer_agent
from agents.reviewer_agent import reviewer_agent
from agents.tool_agent import tool_agent

from rag.qa_chain import build_context

source: str | None


class GraphState(TypedDict):
    question: str
    history: str
    decision: str
    docs: list
    context: str
    answer: str
    reviewed_answer: str
    user_memory: str


def planner_node(state):
    decision = planner_agent(
        state["question"]
    )

    return {
        "decision": decision
    }


def retriever_node(state):
    docs = retriever_agent(
        question=state["question"],
        source=state.get("source")
    )

    context = build_context(
        docs
    )

    return {
        "docs": docs,
        "context": context
    }


def writer_node(state):

    answer = writer_agent(
        question=state["question"],
        context=state.get("context", ""),
        history=state.get("history", ""),
        user_memory=state.get("user_memory", "")
    )

    return {
        "answer": answer
    }


def reviewer_node(state):
    if state.get("decision") == "chat":
        return {
            "reviewed_answer": state.get("answer", "")
        }

    try:
        reviewed_answer = reviewer_agent(
            question=state["question"],
            answer=state["answer"],
            context=state.get("context", "")
        )

        return {
            "reviewed_answer": reviewed_answer
        }

    except Exception:
        return {
            "reviewed_answer": state.get("answer", "")
        }


def tool_node(state):
    answer = tool_agent(
        state["question"]
    )

    return {
        "answer": answer,
        "reviewed_answer": answer
    }


def router(state):
    decision = state["decision"]

    if decision == "tool":
        return "tool"

    if decision == "retrieve":
        return "retriever"

    return "writer"


def build_graph():
    workflow = StateGraph(GraphState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("writer", writer_node)
    workflow.add_node("reviewer", reviewer_node)
    workflow.add_node("tool", tool_node)

    workflow.set_entry_point("planner")

    workflow.add_conditional_edges(
        "planner",
        router,
        {
            "tool": "tool",
            "retriever": "retriever",
            "writer": "writer"
        }
    )

    workflow.add_edge("retriever", "writer")
    workflow.add_edge("writer", "reviewer")

    workflow.set_finish_point("tool")
    workflow.set_finish_point("reviewer")

    return workflow.compile()
