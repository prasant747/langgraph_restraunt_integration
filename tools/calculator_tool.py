import re
from typing import Dict, TypedDict

class State(TypedDict, total=False):
    input: str
    scratchpad: str
    observation: str
    final: str

def calculator(expr: str) -> str:
    try:
        # very restricted eval
        result = eval(expr, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error in calculation: {e}"

def tool_calc(s: State) -> State:
    sp = s.get("scratchpad", "")
    m = re.search(r"calculator\((.*?)\)", sp, re.DOTALL)
    if not m:
        return {"observation": "No valid calculator action found"}
    expr = m.group(1).strip()
    # strip quotes if LLM wrapped the expr
    if (expr.startswith('"') and expr.endswith('"')) or (expr.startswith("'") and expr.endswith("'")):
        expr = expr[1:-1]
    raw = calculator(expr)  # already returns str
    return {"observation": raw}