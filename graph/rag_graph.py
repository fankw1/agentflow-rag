from typing import TypedDict

from langgraph.graph import StateGraph

from agents.planner_agent import planner_agent
from agents.retriever_agent import retriever_agent
from agents.writer_agent import writer_agent

from rag.qa_chain import build_context


class GraphState(TypedDict):

    question: str
    decision: str
    docs: list
    context: str
    answer: str


def planner_node(state):

    decision = planner_agent(
        state["question"]
    )

    return {
        "decision": decision
    }


def retriever_node(state):

    docs = retriever_agent(
        state["question"]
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
        context=state["context"]
    )

    return {
        "answer": answer
    }


def router(state):

    if state["decision"] == "retrieve":
        return "retriever"

    return "writer"


def build_graph():

    workflow = StateGraph(GraphState)

    workflow.add_node(
        "planner",
        planner_node
    )

    workflow.add_node(
        "retriever",
        retriever_node
    )

    workflow.add_node(
        "writer",
        writer_node
    )

    workflow.set_entry_point(
        "planner"
    )

    workflow.add_conditional_edges(
        "planner",
        router,
        {
            "retriever": "retriever",
            "writer": "writer"
        }
    )

    workflow.add_edge(
        "retriever",
        "writer"
    )

    workflow.set_finish_point(
        "writer"
    )

    return workflow.compile()