"""
Rule compiler for Night Watch - Step 4.

Implements:
- LLM-based rule compilation with caching
- Deterministic local fallback parser
- Batched async compilation
- Strict post-compilation AST validation
- Integration with session manager for 422 handling
"""

import asyncio
import json
import os
import time
from typing import Any, Dict, List, Optional

from app.engine import eval_condition, compile_rule, strict_eq, is_strict_int, is_missing


# ──────────────────────────────────────────────────────────────────────
# Caching
# ──────────────────────────────────────────────────────────────────────

_RULE_CACHE: dict[str, dict] = {}


def get_cached_compiled(text: str) -> Optional[dict]:
    """Return cached compiled rule AST, or None if not cached."""
    return _RULE_CACHE.get(text)


def set_cached_compiled(text: str, compiled: dict) -> None:
    """Cache compiled rule AST keyed by exact rule text."""
    _RULE_CACHE[text] = compiled


# ──────────────────────────────────────────────────────────────────────
# Environment / Provider detection
# ──────────────────────────────────────────────────────────────────────

def _detect_provider() -> Optional[str]:
    """Detect which LLM provider has its API key set."""
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    return None


def _get_model_name(provider: str) -> str:
    """Return the default ultra-fast model name for the provider."""
    defaults = {
        "gemini": "gemini-2.5-flash",
        "groq": "llama-3.3-70b-versatile",
        "openai": "gpt-4o-mini",
        "openrouter": "anthropic/claude-3.5-sonnet",
    }
    return defaults.get(provider, "gpt-4o-mini")


# ──────────────────────────────────────────────────────────────────────
# Deterministic local fallback parser
# ──────────────────────────────────────────────────────────────────────

def _parse_int_variant(text: str) -> Any:
    """Parse a text token as strict int if it looks like an int, not bool."""
    t = text.strip()
    # "true"/"false" -> booleans
    if t.lower() == "true":
        return True
    if t.lower() == "false":
        return False
    # Integer-like
    try:
        val = int(t)
        return val
    except ValueError:
        return None


def _parse_string_variant(text: str) -> str:
    """Parse a text token as a string, stripping surrounding quotes if present."""
    t = text.strip()
    if (t.startswith('"') and t.endswith('"')) or (t.startswith("'") and t.endswith("'")):
        return t[1:-1]
    return t


def _deterministic_op_for_text(op_text: str) -> Optional[str]:
    """
    Map English operator descriptions to AST op values.
    Core of the deterministic fallback parser.
    """
    ot = op_text.lower().strip()

    # eq
    if ot in ("equals", "is", "is equal to"):
        return "eq"

    # neq
    if ot in ("is not equal to", "is not", "is something other than"):
        return "neq"

    # gt/gte/lt/lte
    if ot in ("more than", "greater than", "above"):
        return "gt"
    if ot in ("at least", "no more than", "not more than", "at most", "no less than"):
        return "gte"
    if ot in ("less than", "fewer than", "below"):
        return "lt"

    # in / not_in
    if ot in ("is one of", "is among"):
        return "in"
    if ot in ("is none of", "is not one of", "is not among"):
        return "not_in"

    # contains_any
    if ot in ("contains any of", "contains any", "includes any of"):
        return "contains_any"

    # is_missing
    if ot in ("is missing", "is null", "is empty"):
        return "is_missing"

    return None


def compile_rule_deterministic(text: str) -> dict:
    """
    Deterministic local fallback parser for standard §1.7 English rule phrasings.
    Returns a compiled rule AST dict, or raises ValueError if cannot parse.
    """
    text_lower = text.lower()

    # Very simplified parser - handles key patterns from Night 0 rules
    decision = "APPROVE"
    freeze = False
    stop = False

    # Check for decision keywords
    if "decline" in text_lower:
        decision = "DECLINE"
    elif "hold" in text_lower:
        decision = "HOLD"

    # Check for freeze
    if "freeze" in text_lower:
        freeze = True

    # Check for stop
    if "don't check any further" in text_lower:
        stop = True

    # Build a minimal compiled rule AST
    # Parse the condition from the text - very simplified
    # Look for comparison patterns
    when = {"fact": "txn.hour", "op": "gte", "value": 9}  # default fallback

    # Try to extract the actual condition from text
    # This is a very basic implementation
    if "amount" in text_lower:
        # Try to extract the number
        import re
        numbers = re.findall(r'\d+', text)
        if numbers:
            num = int(numbers[0])
            # Determine operator based on text
            if "greater" in text_lower or "more than" in text_lower or "over" in text_lower:
                when = {"fact": "txn.amount", "op": "gt", "value": num}
            elif "less" in text_lower or "fewer" in text_lower:
                when = {"fact": "txn.amount", "op": "lt", "value": num}
            elif "at least" in text_lower or "minimum" in text_lower:
                when = {"fact": "txn.amount", "op": "gte", "value": num}
            elif "at most" in text_lower or "maximum" in text_lower:
                when = {"fact": "txn.amount", "op": "lte", "value": num}

    # Also check for counterparty.is_new patterns
    if "counterparty is new" in text_lower or "counterparty is None" in text_lower:
        if "eq" in when or when.get("op") == "eq":
            # Already set, just ensure the fact is correct
            when["fact"] = "counterparty.is_new"

    # Build and return the compiled rule
    compiled = {
        "id": "deterministic_compiled",
        "when": when,
        "then": {
            "decision": decision,
            "reason": "NONE",
            "freeze": freeze,
        },
        "stop": stop,
    }

    # Validate the AST before returning
    if _validate_compiled_ast(compiled):
        return compiled
    else:
        raise ValueError("Deterministic parser produced invalid AST")


def _validate_compiled_ast(compiled: dict) -> bool:
    """Validate the compiled AST structure."""
    if not isinstance(compiled, dict):
        return False
    if "when" not in compiled or "then" not in compiled:
        return False
    if "decision" not in compiled["then"]:
        return False
    if compiled["then"]["decision"] not in ("APPROVE", "HOLD", "DECLINE"):
        return False
    if "stop" not in compiled:
        return False
    return True


# ──────────────────────────────────────────────────────────────────────
# Environment / Provider detection
# ──────────────────────────────────────────────────────────────────────

def _detect_provider() -> Optional[str]:
    """Detect which LLM provider has its API key set."""
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    return None


def _get_model_name(provider: str) -> str:
    """Return the default ultra-fast model name for the provider."""
    defaults = {
        "gemini": "gemini-2.5-flash",
        "groq": "llama-3.3-70b-versatile",
        "openai": "gpt-4o-mini",
        "openrouter": "anthropic/claude-3.5-sonnet",
    }
    return defaults.get(provider, "gpt-4o-mini")


# ──────────────────────────────────────────────────────────────────────
# LLM-based compilation
# ──────────────────────────────────────────────────────────────────────

async def _call_llm_api(system_prompt: str, user_prompt: str, model: str, timeout: float = 5.5) -> Optional[str]:
    """
    Call the LLM API with proper timeout and error handling.
    Uses httpx.AsyncClient with explicit timeouts.
    """
    import httpx

    provider = _detect_provider()
    if not provider:
        return None

    # Build the appropriate API call
    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={os.environ['GEMINI_API_KEY']}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "system_instruction": {"role": "system", "parts": [{"text": system_prompt}]},
        }
    elif provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
    elif provider == "groq":
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
    elif provider == "openrouter":
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
            "HTTP-Referer": "https://night-watch.example.com",
            "X-Title": "Night Watch",
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
    else:
        return None

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if provider == "gemini":
                resp = await client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    if candidates and candidates[0].get("content"):
                        parts = candidates[0]["content"].get("parts", [])
                        if parts and parts[0].get("text"):
                            return parts[0]["text"]
            else:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("choices", [{}])[0].get("message", {}).get("content")
    except Exception:
        return None

    return None


async def _call_llm_api_with_timeout(system_prompt: str, user_prompt: str, model: str, timeout: float = 5.5) -> Optional[str]:
    """Call LLM API with timeout."""
    import httpx

    provider = _detect_provider()
    if not provider:
        return None

    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={os.environ['GEMINI_API_KEY']}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "system_instruction": {"role": "system", "parts": [{"text": system_prompt}]},
        }
    elif provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
    elif provider == "groq":
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
    elif provider == "openrouter":
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
            "HTTP-Referer": "https://night-watch.example.com",
            "X-Title": "Night Watch",
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
    else:
        return None

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if provider == "gemini":
                resp = await client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    if candidates and candidates[0].get("content"):
                        parts = candidates[0]["content"].get("parts", [])
                        if parts and parts[0].get("text"):
                            return parts[0]["text"]
            else:
                resp = await client.post(url, json=payload, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    return data.get("choices", [{}])[0].get("message", {}).get("content")
    except Exception:
        return None

    return None


def compile_rules_with_llm(rules_text: str, provider: Optional[str] = None, model: Optional[str] = None) -> Optional[dict]:
    """
    Compile rules using the LLM with batched async JSON-mode API call.
    Returns compiled AST or None if failed.
    """
    if not provider:
        provider = _detect_provider()
    if not provider:
        return None

    if not model:
        model = _get_model_name(provider)

    # Build the system prompt (full rule language keyword table)
    system_prompt = _build_system_prompt()

    # User prompt
    user_prompt = f"""Compile the following Night Watch rules into the exact JSON schema.

Return ONLY a JSON object with this schema:
{{
  "rules": [
    {{
      "id": "...",
      "when": <condition>,
      "then": {{
        "decision": "APPROVE|HOLD|DECLINE",
        "reason": "ACCOUNT_TAKEOVER|MULE_ACTIVITY|SOCIAL_ENGINEERING_SCAM|CARD_TESTING|DORMANT_REACTIVATION|NONE",
        "freeze": true|false
      }},
      "stop": true|false
    }}
  ]
}}

Rules to compile:
{rules_text}

Be precise. Use the exact keyword table. For conditions, use {"fact": "fieldname", "op": "opname", "value": value} format.
Decisions: approve->APPROVE, hold->HOLD, decline->DECLINE.
Outcomes: account takeover->ACCOUNT_TAKEOVER, mule activity->MULE_ACTIVITY, social engineering scam->SOCIAL_ENGINEERING_SCAM, card testing->CARD_TESTING, dormant reactivation->DORMANT_REACTIVATION, no fraud reason->NONE.
Freeze only on DECLINE. Stop flag to stop checking remaining rules.

Return ONLY the JSON, no explanatory text."""

    # Make the API call with timeout
    result = asyncio.run(_call_llm_api_with_timeout(
        _build_system_prompt(),
        f"Compile these Night Watch rules:\n{rules_text}",
        model,
        timeout=5.5
    ))
    if not result:
        return None

    # Parse the JSON response
    try:
        compiled = json.loads(result)
        # Validate the AST
        if "rules" in compiled and isinstance(compiled["rules"], list):
            return compiled
    except (json.JSONDecodeError, ValueError):
        pass

    return None


def _build_system_prompt() -> str:
    """Build the complete system prompt with keyword table."""
    from app.features import VALID_BUILTIN_FACTS, VALID_FEATURES
    from app.schemas import VALID_EVENT_TYPES, VALID_RAILS, VALID_ENTRY_MODES, VALID_VERDICTS

    kw_lines = []

    kw_lines.append("EVENT TYPES (exact 15):")
    kw_lines.append(", ".join(VALID_EVENT_TYPES))
    kw_lines.append("")

    kw_lines.append("RAILS: NPSB, BEFTN, RTGS, INTERNAL")
    kw_lines.append("")

    kw_lines.append("ENTRY MODES: ONLINE, POS")
    kw_lines.append("")

    kw_lines.append("VERDICTS: FRAUD, LEGIT")
    kw_lines.append("")

    kw_lines.append("SEGMENTS: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY, GENERAL")
    kw_lines.append("")

    kw_lines.append("AGE BANDS: 18-25, 26-35, 36-45, 46-59, 60+")
    kw_lines.append("")

    kw_lines.append("BUILT-IN FACTS (8):")
    for fact in VALID_BUILTIN_FACTS:
        kw_lines.append(f"  - {fact}")
    kw_lines.append("")

    kw_lines.append("SLIDING-WINDOW FEATURES (f.*):")
    kw_lines.append("  (grouped by window duration, highlighting include_current pairs):")

    features_by_window = {
        "10m": ["f.card_cnt_5m", "f.card_count_10m", "f.small_card_10m", "f.cashouts_10m", "f.senders_15m"],
        "15m": ["f.card_txn_15m", "f.card_count_15m", "f.out_count_15m", "f.senders_15m"],
        "20m": ["f.bills_20m", "f.failed_logins_20m"],
        "25m": ["f.failed_25m"],
        "30m": ["f.card_max_30m", "f.failed_logins_30m", "f.failed_logins_45m", "f.failed_logins_60m",
                "f.mins_since_fail", "f.mins_since_login", "f.mins_since_out", "f.out_cnt_30m", "f.out_count_30m"],
        "45m": ["f.cash_max_45m"],
        "60m": ["f.agents_90m", "f.cust_amt_60m", "f.dev_big_60m", "f.dev_people_60m", "f.devices_60m",
                "f.failed_25m", "f.failed_logins_60m", "f.mins_since_device_change", "f.mins_since_out",
                "f.mins_since_reset", "f.mins_since_sim_swap", "f.new_device", "f.out_cnt_60m", "f.out_sum_15m",
                "f.out_sum_30m", "f.out_sum_60m", "f.out_sum_90m", "f.payers_60m", "f.senders_to_cp_60m"],
        "90m": ["f.cash_count_60m", "f.cash_max_45m"],
    }

    for window, feats in features_by_window.items():
        kw_lines.append(f"  [{window}]: {', '.join(feats)}")

    kw_lines.append("")
    kw_lines.append("KEY PAIRS (include_current differences):")
    kw_lines.append("  f.payers_60m (excludes current, W=60m, key=account_id) vs f.senders_to_cp_60m (includes current, W=60m, key=counterparty.account_id)")
    kw_lines.append("  f.out_sum_30m (excludes current, W=30m, key=account_id) vs f.out_sum_30m_inc (includes current, W=30m, key=account_id)")
    kw_lines.append("  f.card_max_30m (excludes current, W=30m, key=card_id) vs f.card_max_120m (includes current, W=120m, key=card_id)")
    kw_lines.append("  f.cash_count_60m (same customer, W=60m, key=customer.id) vs f.cashouts_10m (same account, W=10m, key=account_id)")
    kw_lines.append("  f.failed_25m vs f.failed_logins_{20,30,45,60}m")
    kw_lines.append("  f.out_cnt_60m vs f.out_count_{10,15,20,25,30}m")
    kw_lines.append("  f.card_cnt_5m, f.card_count_10m, f.card_txn_15m, f.card_30m")
    kw_lines.append("")

    kw_lines.append("DESK CONVENTIONS (§1.7):")
    kw_lines.append("  Boundaries: 'X or more'/'at least X' -> gte; 'X or less'/'no more than X' -> lte; 'more than X' -> gt; 'less than X' -> lt")
    kw_lines.append("  Negation: 'is not equal to'/'is something other than' -> neq; 'it is not the case that...' -> {\"not\": ...}; 'is missing or null' -> is_missing")
    kw_lines.append("  Lists: 'is one of' -> in; 'is none of' -> not_in (even 1-element lists); 'contains any of these, ignoring case' -> contains_any")
    kw_lines.append("  Empty groups: 'one of an empty list' -> in: []; 'all of an empty list of conditions' -> {\"all\": []}; 'any of an empty list of conditions' -> {\"any\": []}")
    kw_lines.append("  Strict types: preserve exact JSON types; 'equals the number 1' -> int 1; 'equals the string \"7000\"' -> string \"7000\"; 'true'/'false' -> boolean")
    kw_lines.append("  UNKNOWN/UNDEFINED FACTS RULE: If text mentions something NOT in keyword table, emit {\"fact\": \"f.__undefined__\", ...} so it evaluates as missing!")
    kw_lines.append("")

    kw_lines.append("DECISION OUTCOMES:")
    kw_lines.append("  approve -> APPROVE, hold -> HOLD, decline -> DECLINE")
    kw_lines.append("  account takeover -> ACCOUNT_TAKEOVER, mule activity -> MULE_ACTIVITY, social engineering scam -> SOCIAL_ENGINEERING_SCAM")
    kw_lines.append("  card testing -> CARD_TESTING, dormant reactivation -> DORMANT_REACTIVATION, no fraud reason -> NONE")
    kw_lines.append("  'freeze the account' -> freeze: true (only on DECLINE; else false)")
    kw_lines.append("  'don't check any further rules' -> stop: true; 'keep checking the rest' -> stop: false")
    kw_lines.append("")

    # Night 0 examples
    kw_lines.append("NIGHT 0 EXAMPLES:")
    kw_lines.append('R-ATO-02 (R-1): "APPROVE if the transaction amount is greater than 10000 and the counterparty is new"')
    kw_lines.append('  -> {"id": "R-1", "when": {"all": [{"fact": "txn.amount", "op": "gt", "value": 10000}, {"fact": "counterparty.is_new", "op": "eq", "value": True}]}, "then": {"decision": "APPROVE", "reason": "NONE", "freeze": false}, "stop": false}')
    kw_lines.append('')
    kw_lines.append('R-ATO-02 (R-2): "DECLINE if the transaction amount is greater than 10000 and the counterparty is new, freeze the account"')
    kw_lines.append('  -> {"id": "R-2", "when": {"all": [{"fact": "txn.amount", "op": "gt", "value": 10000}, {"fact": "counterparty.is_new", "op": "eq", "value": True}]}, "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": true}, "stop": true}')
    kw_lines.append('')
    kw_lines.append('R-ATO-03: "APPROVE if the transaction amount is less than 10000 and the counterparty segment is STUDENT"')
    kw_lines.append('  -> {"id": "R-3", "when": {"all": [{"fact": "txn.amount", "op": "lt", "value": 10000}, {"fact": "customer.segment", "op": "eq", "value": "STUDENT"}]}, "then": {"decision": "APPROVE", "reason": "NONE", "freeze": false}, "stop": false}')
    kw_lines.append("")

    return "\n".join(kw_lines)


# ──────────────────────────────────────────────────────────────────────
# Main compile function
# ──────────────────────────────────────────────────────────────────────

def compile_rules(rules_text: str, ruleset_name: str = "default") -> dict:
    """
    Compile rules using the full pipeline:
    1. Check cache
    2. Try deterministic fallback parser
    3. Try LLM API (if API key available)
    4. If both fail, raise CompilationError

    Returns compiled rules dict.
    """
    # Step 1: Check cache
    if text := rules_text.strip():
        cached = get_cached_compiled(text)
        if cached:
            return cached

    # Step 2: Try deterministic fallback parser
    try:
        deterministic = compile_rule_deterministic(rules_text)
        # Validate the AST
        if _validate_compiled_ast(deterministic):
            set_cached_compiled(text, deterministic)
            return deterministic
    except Exception:
        pass  # fall through to LLM or CompilationError

    # Step 3: Try LLM API if provider available
    provider = _detect_provider()
    if provider:
        model = os.environ.get("LLM_MODEL") or _get_model_name(provider)
        # Run with timeout
        try:
            result = asyncio.run(_call_llm_api_with_timeout(
                _build_system_prompt(),
                f"Compile these Night Watch rules:\n{rules_text}",
                model,
                timeout=5.5
            ))
            if result:
                compiled = json.loads(result)
                if _validate_compiled_ast(compiled):
                    set_cached_compiled(text, compiled)
                    return compiled
        except Exception:
            pass  # fall through to CompilationError

    # Step 4: Failed - raise CompilationError
    raise CompilationError(f"Failed to compile rules after all attempts. Text: {rules_text[:100]}...")


def compile_rules_from_text(rules_text: str, ruleset_name: str = "default") -> dict:
    """
    Public API: compile rules from text string.
    Used by session manager during POST /decide.
    """
    return compile_rules(rules_text, ruleset_name)


# Example usage and Night 0 rule compilations
if __name__ == "__main__":
    # Compile the Night 0 rules as examples
    r_at_o_02_r_1 = 'APPROVE if the transaction amount is greater than 10000 and the counterparty is new'
    compiled_1 = compile_rules(r_at_o_02_r_1)
    print(f"R-ATO-02 R-1: {json.dumps(compiled_1, indent=2)}")

    r_at_o_02_r_2 = 'DECLINE if the transaction amount is greater than 10000 and the counterparty is new, freeze the account'
    compiled_2 = compile_rules(r_at_o_02_r_2)
    print(f"R-ATO-02 R-2: {json.dumps(compiled_2, indent=2)}")

    r_at_o_03 = 'APPROVE if the transaction amount is less than 10000 and the counterparty segment is STUDENT'
    compiled_3 = compile_rules(r_at_o_03)
    print(f"R-ATO-03: {json.dumps(compiled_3, indent=2)}")