from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
import os
from dotenv import load_dotenv
import re, json
import requests
from typing import TypedDict
from tools.ml_tool import tool_ml
from tools.calculator_tool import tool_calc

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

class State(TypedDict, total=False):
    input: str
    scratchpad: str
    observation: str
    final: str

def react_router(s: State) -> str:
    sp = (s.get("scratchpad") or "").lower()
    if "final answer" in sp:
        return "end"
    if "calculator(" in sp:
        return "calc"
    if "ml_predict" in sp or "ml_predict_price" in sp:
        return "ml"
    if "search(" in sp:
        return "search"
    return "end"

def llm_agent(s: State) -> State:
    q = s.get("input", "")
    obs = (s.get("observation") or "").strip()

    if not obs:
        # Phase 1: No observation yet -> let model choose tool or final
        prompt = rf"""You are an agent with two tools:
1) calculator(expr) — evaluate math (e.g. 2+3*4)
2) ml_predict_price("<JSON>") — predict total price for dish+quantity. Example: {{"dish_name":"Margherita Pizza","quantity":2}}

Rules:
- If math needed: Action: calculator(<expr>)
- If price prediction needed: Action: ml_predict_price("<compact JSON>")
- If you can answer directly: Final Answer: <text>
- Always include ONE short Thought line.

Example (calc):
User: What is 12*(3+4)?
Thought: compute it
Action: calculator(12*(3+4))

Example (ML):
User: How much will 2 Margherita Pizzas cost?
Thought: use the price model
Action: ml_predict_price("{{\"dish_name\":\"Margherita Pizza\",\"quantity\":2}}")

Now respond for:
User question: {q}
Observation so far: {obs}
"""
    else:
        # Phase 2: Observation exists -> force Final Answer
        prompt = f"""You have the user's question and an observation from a tool.
Do NOT call any tools. Use the observation to give a short final answer.

User question: {q}
Tool observation: {obs}

Output exactly: Final Answer: <concise answer>
"""

    out = llm.invoke(prompt).content.strip()
    print("\n🔹 LLM Agent output:\n", out)
    return {"scratchpad": out}

g = StateGraph(State)

# Nodes
g.add_node("llm", llm_agent)
g.add_node("calc", tool_calc)
g.add_node("ml", tool_ml)   # 👈 new ML tool node

# Start flow
g.add_edge(START, "llm")

# Conditional routing from LLM
g.add_conditional_edges(
    "llm",
    react_router,
    {
        "calc": "calc",
        "ml": "ml",   # 👈 added ML branch
        "end": END
    }
)

# After tool → back to LLM
g.add_edge("calc", "llm")
g.add_edge("ml", "llm")   # 👈 loop ML back into LLM

graph = g.compile()

# if __name__ == "__main__":
#     result = graph.invoke({"input": "How much will 3 Margherita Pizzas cost?"})
#     print("FINAL:", result.get("final") or result.get("observation"))


from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="LangGraph Agent API", version="0.1")

class AskRequest(BaseModel):
    query: str

@app.post("/ask")
def ask_agent(req: AskRequest):
    try:
        result = graph.invoke({"input": req.query})
        answer = result.get("final") or result.get("observation") or "No answer"
        return {"success": True, "query": req.query, "answer": answer}
    except Exception as e:
        return {"success": False, "error": str(e)}
