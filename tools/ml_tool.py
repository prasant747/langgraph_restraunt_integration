import re
import json
import os
import time
from typing import Tuple, Dict, Any
import requests
from requests.exceptions import RequestException

from dotenv import load_dotenv
load_dotenv()   # loads .env into process-wide environment

ML_API_URL = os.getenv("ML_API_URL")
ML_HEADERS = {"Content-Type": "application/json"}

def _validate_payload(payload):
    """
    Validate and coerce the incoming payload for the ML API.
    Always returns dish_name, quantity, is_combo, is_weekend.
    """
    if not isinstance(payload, dict):
        return False, "payload must be a JSON object"

    dish = payload.get("dish_name")
    if not dish or not isinstance(dish, str):
        return False, "dish_name must be a non-empty string"
    dish = dish.strip()
    if len(dish) > 200:
        return False, "dish_name too long"

    # quantity
    try:
        qty = int(payload.get("quantity", 1))
    except Exception:
        return False, "quantity must be an integer"
    if qty < 1 or qty > 100:
        return False, "quantity must be between 1 and 100"

    # is_combo, is_weekend → default to 0 if missing
    def _to_flag(x):
        if isinstance(x, bool):
            return 1 if x else 0
        try:
            xi = int(x)
            return 1 if xi else 0
        except Exception:
            return 0

    is_combo = _to_flag(payload.get("is_combo", 0))
    is_weekend = _to_flag(payload.get("is_weekend", 0))

    sanitized = {
        "dish_name": dish,
        "quantity": qty,
        "is_combo": is_combo,
        "is_weekend": is_weekend
    }
    return True, sanitized

def _extract_payload_from_scratchpad(scratchpad: str):
    """
    Look for ml_predict(...) or ml_predict_price(...) in the agent scratchpad.
    Return (True, payload_dict) or (False, error_message).
    """
    m = re.search(r"ml_predict(?:_price)?\s*\(\s*(.*?)\s*\)", scratchpad, re.IGNORECASE | re.DOTALL)
    if not m:
        return False, "ML: no valid ml_predict(...) found in agent output"

    arg = m.group(1).strip()
    # strip quotes if wrapped
    if (arg.startswith('"') and arg.endswith('"')) or (arg.startswith("'") and arg.endswith("'")):
        arg = arg[1:-1]

    # attempt to parse JSON
    try:
        payload = json.loads(arg)
    except Exception:
        try:
            # Handle escaped JSON like {\"dish_name\":\"Pizza\"}
            if '\\"' in arg:
                unescaped = arg.encode().decode("unicode_escape")
                payload = json.loads(unescaped)
            else:
                raise
        except Exception:
            # try to repair common issues (unquoted keys, single quotes)
            repaired = re.sub(r'([{\s,])([A-Za-z0-9_]+)\s*:', r'\1"\2":', arg).replace("'", '"')
            try:
                payload = json.loads(repaired)
            except Exception:
                try:
                    payload = eval(arg, {"__builtins__": {}}, {})
                except Exception:
                    return False, "ML: could not parse payload (provide JSON)."

    # validate
    ok, out = _validate_payload(payload)
    if not ok:
        return False, f"ML: invalid payload - {out}"
    return True, out

# tool_ml.py (part 3) — main tool function

def tool_ml(state: dict) -> dict:
    scratchpad = state.get("scratchpad", "") or ""

    # Step 1: extract & validate payload
    ok, out = _extract_payload_from_scratchpad(scratchpad)
    if not ok:
        return {"observation": out}  # return error message as observation
    payload = out  # sanitized dict

    # Step 2: call ML API
    try:
        resp = requests.post(ML_API_URL, json=payload, headers=ML_HEADERS, timeout=5.0)
    except Exception as e:
        return {"observation": f"ML: API call failed - {e}"}

    if resp.status_code != 200:
        return {"observation": f"ML: API error {resp.status_code} - {resp.text[:200]}"}

    try:
        j = resp.json()
    except Exception as e:
        return {"observation": f"ML: invalid JSON response - {e}"}

    # Step 3: normalize response
    if j.get("success") and "predicted_price" in j:
        return {"observation": f"PREDICTION: estimated_price: ₹{j['predicted_price']}"}
    return {"observation": "ML: unexpected response " + str(j)[:200]}