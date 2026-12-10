"""
Rule engine for Night Watch fraud rule language.

Implements:
- Compiled rule AST with strict operator semantics (Rule Language §1.3-1.4)
- Rule evaluation order & combining matched rules (Rule Language §1.2)
- Exact 7-step bank decision pipeline (Problem Statement §10.2)
- ANALYST_VERDICT mechanics (Problem Statement §10.4)
"""

from typing import Any, Dict, List, Optional, Set, Tuple, Union
import unicodedata

from app.features import (
    VALID_BUILTIN_FACTS,
    VALID_EVENT_FIELDS,
    VALID_FEATURES,
    compute_builtin_facts,
    compute_features_for_event,
    get_event_field,
    to_dhaka_ts,
)


# ──────────────────────────────────────────────────────────────────────
# Strict comparison helpers
# ──────────────────────────────────────────────────────────────────────

def strict_eq(a: Any, b: Any) -> bool:
    """Strict equality: False if bool/int type mismatch, else type(a) is type(b) and a == b."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return type(a) is type(b) and a == b


def is_strict_int(x: Any) -> bool:
    """Check if value is a strict int (not bool)."""
    return isinstance(x, int) and not isinstance(x, bool)


def is_missing(x: Any) -> bool:
    """True iff fact value is None (absent or null)."""
    return x is None


# ──────────────────────────────────────────────────────────────────────
# Condition evaluation
# ──────────────────────────────────────────────────────────────────────

def _resolve_fact_value(
    fact_name: str,
    facts: Dict[str, Any],
    features: Dict[str, Any],
    event: Optional[dict] = None,
) -> Any:
    """Resolve a fact/feature/event-field name to its value, or None if missing."""
    if not isinstance(fact_name, str):
        return None
    if fact_name.startswith("event."):
        path = fact_name[len("event."):]
        if event is not None and path in VALID_EVENT_FIELDS:
            return get_event_field(event, path)
        if facts and fact_name in facts:
            return facts[fact_name]
        return None
    if facts and fact_name in facts:
        return facts[fact_name]
    if features and fact_name in features:
        return features[fact_name]
    return None


def eval_condition(
    condition: dict,
    facts: Dict[str, Any],
    features: Dict[str, Any],
    event: Optional[dict] = None,
) -> bool:
    """
    Evaluate a rule condition tree against facts, features, and current event.
    Condition forms:
    - {"all": [c1, ...]} -> all(...)  (empty list -> True)
    - {"any": [c1, ...]} -> any(...)  (empty list -> False)
    - {"not": c}         -> not eval(c)
    - {"fact": f, "op": op, "value": v}
    """
    if not isinstance(condition, dict):
        return False

    if "all" in condition:
        children = condition["all"]
        if not isinstance(children, list):
            return False
        return all(eval_condition(c, facts, features, event) for c in children)

    if "any" in condition:
        children = condition["any"]
        if not isinstance(children, list):
            return False
        return any(eval_condition(c, facts, features, event) for c in children)

    if "not" in condition:
        child = condition["not"]
        if not isinstance(child, dict):
            return False
        return not eval_condition(child, facts, features, event)

    if "fact" in condition:
        fact_name = condition["fact"]
        op = condition.get("op")
        fact_val = _resolve_fact_value(fact_name, facts, features, event)

        # is_missing ignores value and returns True iff fact is missing/null
        if op == "is_missing":
            return is_missing(fact_val)

        # For all other operators, missing/null fact is False (even neq and not_in)
        if is_missing(fact_val):
            return False

        if "value" not in condition or condition["value"] is None:
            return False
        v = condition["value"]

        if op == "eq":
            return strict_eq(fact_val, v)

        if op == "neq":
            if isinstance(fact_val, bool) != isinstance(v, bool):
                return False
            if type(fact_val) is not type(v):
                return False
            return fact_val != v

        if op in ("gt", "gte", "lt", "lte"):
            if not is_strict_int(fact_val) or not is_strict_int(v):
                return False
            if op == "gt":
                return fact_val > v
            if op == "gte":
                return fact_val >= v
            if op == "lt":
                return fact_val < v
            if op == "lte":
                return fact_val <= v

        if op == "in":
            if not isinstance(v, list):
                return False
            if not v:
                return False
            return any(strict_eq(fact_val, elem) for elem in v)

        if op == "not_in":
            if not isinstance(v, list):
                return False
            if not v:
                return True
            return all(not strict_eq(fact_val, elem) for elem in v)

        if op == "contains_any":
            if not isinstance(fact_val, str) or not isinstance(v, list):
                return False
            if not v:
                return False
            norm_fact = unicodedata.normalize("NFC", fact_val).lower()
            for elem in v:
                if not isinstance(elem, str):
                    continue
                norm_elem = unicodedata.normalize("NFC", elem).lower()
                if norm_elem in norm_fact:
                    return True
            return False

        return False

    return False


# ──────────────────────────────────────────────────────────────────────
# Rule AST helpers
# ──────────────────────────────────────────────────────────────────────

def collect_referenced_facts_and_features(
    condition: dict,
    facts_ref: Set[str],
    features_ref: Set[str],
) -> Tuple[Set[str], Set[str]]:
    """
    Recursively collect all fact names and feature names referenced
    inside a condition tree.
    """
    if not isinstance(condition, dict):
        return facts_ref, features_ref

    if "fact" in condition:
        fact_name = condition["fact"]
        if isinstance(fact_name, str):
            if fact_name.startswith("f."):
                features_ref.add(fact_name)
            else:
                facts_ref.add(fact_name)

    elif "all" in condition and isinstance(condition["all"], list):
        for item in condition["all"]:
            if isinstance(item, dict):
                collect_referenced_facts_and_features(item, facts_ref, features_ref)

    elif "any" in condition and isinstance(condition["any"], list):
        for item in condition["any"]:
            if isinstance(item, dict):
                collect_referenced_facts_and_features(item, facts_ref, features_ref)

    elif "not" in condition and isinstance(condition["not"], dict):
        collect_referenced_facts_and_features(condition["not"], facts_ref, features_ref)

    return facts_ref, features_ref


def compile_rule(rule_dict: dict) -> dict:
    """Validate and normalize a pre-compiled rule dict."""
    if not isinstance(rule_dict, dict):
        raise ValueError("Rule must be a dict")

    rule_id = rule_dict.get("id", "unknown")
    priority = rule_dict.get("priority", 0)
    enabled = rule_dict.get("enabled", True)
    when = rule_dict.get("when", {"all": []})
    then = rule_dict.get("then", {"decision": "APPROVE", "reason": "NONE", "freeze": False})
    stop = rule_dict.get("stop", False)

    then_decision = then.get("decision", "APPROVE") if isinstance(then, dict) else "APPROVE"
    then_reason = then.get("reason", "NONE") if isinstance(then, dict) else "NONE"
    then_freeze = bool(then.get("freeze", False)) if isinstance(then, dict) and then_decision == "DECLINE" else False

    if not isinstance(when, dict):
        when = {"all": [when]} if when else {"all": []}

    return {
        "id": str(rule_id),
        "priority": int(priority),
        "enabled": bool(enabled),
        "when": when,
        "then": {
            "decision": then_decision,
            "reason": str(then_reason),
            "freeze": then_freeze,
        },
        "stop": bool(stop),
    }


# ──────────────────────────────────────────────────────────────────────
# 7-Step Decision Pipeline
# ──────────────────────────────────────────────────────────────────────

class NightWatchEngine:
    """
    Implements the exact 7-step bank decision pipeline for money events
    and side-effect processing for non-money events.
    """

    def __init__(self, session):
        self.session = session

    def process_non_money_event(self, event_type: str) -> dict:
        """Process non-money events: return ACK."""
        return {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        }

    def process_money_in(self, event: dict) -> dict:
        """Step 1: SALARY_CREDIT, REMITTANCE_IN - credit amount even if frozen."""
        account_id = event.get("account_id", "")
        amount = event.get("amount", 0)

        if account_id not in self.session.balances:
            self.session.balances[account_id] = 0
        self.session.balances[account_id] += amount

        new_bal = self.session.balances[account_id]
        self.session.history.append(event)
        if hasattr(self.session, "events_by_seq") and "seq" in event:
            self.session.events_by_seq[event["seq"]] = event

        return {
            "decision": "APPROVE",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
            "balance_after": new_bal,
            "explanation": f"APPROVE incoming {event.get('type', 'CREDIT')} of {amount} Taka to {account_id}.",
        }

    def check_frozen(self, account_id: str, amount: int, event: dict) -> Optional[dict]:
        """Step 2: Frozen account -> DECLINE with ACCOUNT_FROZEN."""
        if account_id in self.session.frozen_accounts:
            current_bal = self.session.balances.get(account_id, 0)
            self.session.history.append(event)
            if hasattr(self.session, "events_by_seq") and "seq" in event:
                self.session.events_by_seq[event["seq"]] = event
            return {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": current_bal,
                "explanation": f"DECLINE because account {account_id} is frozen.",
            }
        return None

    def check_insufficient_funds(self, account_id: str, amount: int, event: dict) -> Optional[dict]:
        """Step 3: Available balance < amount -> DECLINE with INSUFFICIENT_FUNDS."""
        current_bal = self.session.balances.get(account_id, 0)
        if current_bal < amount:
            self.session.history.append(event)
            if hasattr(self.session, "events_by_seq") and "seq" in event:
                self.session.events_by_seq[event["seq"]] = event
            return {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": current_bal,
                "explanation": f"DECLINE due to insufficient funds on {account_id} (available={current_bal}, amount={amount}).",
            }
        return None

    def run_rule_engine(
        self,
        event: dict,
        rules_or_ruleset: Union[List[dict], dict],
        default_outcome: Optional[dict] = None,
    ) -> dict:
        """
        Step 4: Evaluate enabled rules of the live ruleset against the event.
        Returns decision, reason_codes, matched_rules, should_freeze, actions, facts.
        """
        if isinstance(rules_or_ruleset, dict):
            raw_rules = rules_or_ruleset.get("rules", [])
            if default_outcome is None:
                default_outcome = rules_or_ruleset.get("default")
        else:
            raw_rules = rules_or_ruleset or []

        enabled_compiled = [
            compile_rule(r)
            for r in raw_rules
            if r.get("enabled", True)
        ]
        sorted_rules = sorted(
            enabled_compiled,
            key=lambda r: (r["priority"], r["id"]),
        )

        # 1. Collect all referenced built-in facts and f.* features across ALL enabled rules
        facts_ref: Set[str] = set()
        features_ref: Set[str] = set()
        for compiled in sorted_rules:
            collect_referenced_facts_and_features(compiled["when"], facts_ref, features_ref)

        # 2. Compute only the referenced built-in facts and f.* features
        all_builtin = compute_builtin_facts(event, self.session)
        req_builtin_names = facts_ref & VALID_BUILTIN_FACTS
        req_feature_names = features_ref & VALID_FEATURES

        computed_features = compute_features_for_event(
            req_feature_names,
            event,
            self.session.history,
        )

        # Response facts: built-in facts + f.* features read by enabled rules (no event.* fields)
        response_facts: Dict[str, Any] = {}
        for name in req_builtin_names:
            response_facts[name] = all_builtin.get(name)
        for name in req_feature_names:
            response_facts[name] = computed_features.get(name)

        # 3. Evaluate rules in (priority, id) order
        matched_rules: List[dict] = []
        decisions: List[dict] = []

        for compiled in sorted_rules:
            if eval_condition(compiled["when"], all_builtin, computed_features, event=event):
                matched_rules.append(compiled)
                decisions.append(compiled["then"])
                if compiled.get("stop", False):
                    break

        # 4. Determine decision & reason_codes
        if not decisions:
            default = default_outcome or {"decision": "APPROVE", "reason": "NONE"}
            final_decision = default.get("decision", "APPROVE")
            default_reason = default.get("reason", "NONE")
            reason_codes = [default_reason] if default_reason else ["NONE"]
            should_freeze = False
        else:
            decision_order = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}
            final_decision = max(
                (d.get("decision", "APPROVE") for d in decisions),
                key=lambda dec: decision_order.get(dec, 0),
            )

            reason_codes = []
            seen: Set[str] = set()
            for d in decisions:
                r = d.get("reason", "NONE")
                if r and r != "NONE" and r not in seen:
                    seen.add(r)
                    reason_codes.append(r)
            if not reason_codes:
                reason_codes = ["NONE"]

            should_freeze = (
                final_decision == "DECLINE"
                and any(
                    r["then"].get("decision") == "DECLINE" and r["then"].get("freeze", False)
                    for r in matched_rules
                )
            )

        actions = (
            [{"type": "FREEZE", "account_id": event.get("account_id", "")}]
            if should_freeze
            else []
        )

        return {
            "decision": final_decision,
            "reason_codes": reason_codes,
            "matched_rules": [r["id"] for r in matched_rules],
            "should_freeze": should_freeze,
            "actions": actions,
            "facts": response_facts,
        }

    def run_pipeline(
        self,
        event: dict,
        rules_or_ruleset: Union[List[dict], dict],
    ) -> dict:
        """
        Execute the exact 7-step bank decision pipeline for money events.
        """
        account_id = event.get("account_id", "")
        amount = event.get("amount", 0)
        event_type = event.get("type", "")
        rail = event.get("rail", "")
        cp = event.get("counterparty") or {}
        cp_account_id = cp.get("account_id", "")

        # Step 1: Money-in events
        if event_type in ("SALARY_CREDIT", "REMITTANCE_IN"):
            return self.process_money_in(event)

        # Step 2: Frozen account check (money-out)
        freeze_result = self.check_frozen(account_id, amount, event)
        if freeze_result:
            return freeze_result

        # Step 3: Insufficient funds check (money-out)
        insuff_result = self.check_insufficient_funds(account_id, amount, event)
        if insuff_result:
            return insuff_result

        # Step 4: Rule engine
        engine_result = self.run_rule_engine(event, rules_or_ruleset)
        decision = engine_result["decision"]
        reason_codes = engine_result["reason_codes"]
        matched_rules = engine_result["matched_rules"]
        facts = engine_result["facts"]

        # Step 5: Hold capacity
        if decision == "HOLD":
            dt = to_dhaka_ts(event["ts"])
            bucket = (dt.year, dt.month, dt.day, dt.hour)
            holds = self.session.holds_per_hour.get(bucket, 0)
            hold_capacity = self.session.config.get("hold_capacity_per_hour", 0) if self.session.config else 0
            if holds >= hold_capacity:
                decision = "APPROVE"
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            else:
                self.session.holds_per_hour[bucket] = holds + 1

        # Step 6: Freeze
        if decision == "DECLINE" and engine_result.get("should_freeze", False):
            freeze_actions = [{"type": "FREEZE", "account_id": account_id}]
            self.session.frozen_accounts.add(account_id)
        else:
            freeze_actions = []

        # Step 7: Apply money effect & store
        current_bal = self.session.balances.get(account_id, 0)
        if decision == "APPROVE":
            self.session.balances[account_id] = current_bal - amount
            if rail == "INTERNAL" and cp_account_id:
                self.session.balances[cp_account_id] = self.session.balances.get(cp_account_id, 0) + amount
            balance_after = self.session.balances[account_id]

        elif decision == "HOLD":
            self.session.balances[account_id] = current_bal - amount
            hold_seq = event["seq"]
            self.session.open_holds[hold_seq] = {
                "account_id": account_id,
                "amount": amount,
                "rail": rail,
                "counterparty_account_id": cp_account_id,
            }
            balance_after = self.session.balances[account_id]

        else:  # DECLINE
            balance_after = current_bal

        # Record processed event in history
        self.session.history.append(event)
        if hasattr(self.session, "events_by_seq") and "seq" in event:
            self.session.events_by_seq[event["seq"]] = event

        # Build human-readable explanation
        reason_str = ", ".join(reason_codes)
        matched_str = ", ".join(matched_rules) or "default"
        facts_str = ", ".join(f"{k}={v}" for k, v in facts.items())
        explanation = f"{decision} by {matched_str} ({reason_str})"
        if facts_str:
            explanation += f"; facts: {facts_str}"
        if freeze_actions:
            explanation += f"; froze {account_id}"
        explanation += "."

        return {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": freeze_actions,
            "balance_after": balance_after,
            "facts": facts,
            "explanation": explanation,
        }


# ──────────────────────────────────────────────────────────────────────
# ANALYST_VERDICT Mechanics
# ──────────────────────────────────────────────────────────────────────

def process_analyst_verdict(
    session,
    ref_seq: int,
    verdict: str,
    event: Optional[dict] = None,
) -> dict:
    """
    Process ANALYST_VERDICT(ref_seq, verdict) per Problem Statement §10.4.
    """
    ref_event = session.events_by_seq.get(ref_seq)

    if ref_seq in session.open_holds:
        hold = session.open_holds.pop(ref_seq)

        if verdict == "FRAUD":
            acc_id = hold.get("account_id", "")
            session.balances[acc_id] = session.balances.get(acc_id, 0) + hold.get("amount", 0)

        elif verdict == "LEGIT" and hold.get("rail") == "INTERNAL":
            cp_id = hold.get("counterparty_account_id", "")
            if cp_id:
                session.balances[cp_id] = session.balances.get(cp_id, 0) + hold.get("amount", 0)

    # Independently: if ref_event is a TRANSFER and verdict == FRAUD, mark payee confirmed fraud
    if ref_event and ref_event.get("type") == "TRANSFER" and verdict == "FRAUD":
        cp_acc = ref_event.get("counterparty", {}).get("account_id")
        if cp_acc:
            session.confirmed_fraud_payees.add(cp_acc)

    if event is not None:
        session.history.append(event)
        if hasattr(session, "events_by_seq") and "seq" in event:
            session.events_by_seq[event["seq"]] = event

    return {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }
