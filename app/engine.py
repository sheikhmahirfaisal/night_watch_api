"""
Rule engine for Night Watch fraud rule language - Step 3.

Implements:
- Compiled rule AST with strict operator semantics
- Rule evaluation order & combining matched rules
- Exact 7-step bank decision pipeline
- ANALYST_VERDICT mechanics
"""

from typing import Any, Dict, List, Optional, Set, Tuple
from datetime import datetime, timedelta, date
import unicodedata


# ──────────────────────────────────────────────────────────────────────
# Strict comparison helpers
# ──────────────────────────────────────────────────────────────────────

def strict_eq(a: Any, b: Any) -> bool:
    """Strict equality: False if bool/int type mismatch, else type(a) is type(b) and a == b."""
    a_is_bool = isinstance(a, bool)
    b_is_bool = isinstance(b, bool)
    if a_is_bool != b_is_bool:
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

def eval_condition(
    condition: dict,
    facts: Dict[str, Any],
    features: Dict[str, Any],
) -> bool:
    """
    Evaluate a rule condition tree against facts and features.
    Condition forms:
    - {"all": [c1, ...]} -> all(...)
    - {"any": [c1, ...]} -> any(...)
    - {"not": c} -> not eval(c)
    - {"fact": f, "op": op, "value": v}: applies operator to fact value
    """
    if not isinstance(condition, dict):
        return False

    # Get the top-level key and its value
    top_key = next(iter(condition.keys()))
    top_val = condition[top_key]

    # Retrieve op and value from the FULL condition dict (not from top_val which is just the fact name)
    condition_op = condition.get("op")
    condition_value = condition.get("value")

    if top_key == "all":
        # {"all": [c1, ...]} -> all(...)
        # Empty list is True
        if not isinstance(top_val, list):
            return False
        return all(eval_condition(c, facts, features) for c in top_val)

    if top_key == "any":
        # {"any": [c1, ...]} -> any(...)
        # Empty list is False
        if not isinstance(top_val, list):
            return False
        return any(eval_condition(c, facts, features) for c in top_val)

    if top_key == "not":
        # {"not": c} -> not eval(c)
        if not isinstance(top_val, dict):
            return False
        return not eval_condition(top_val, facts, features)

    if top_key == "fact":
        # {"fact": "x", "op": "in", "value": [1, 2]}
        # top_val is the fact name string "x"
        fact_name = top_val

        # Look up fact value: check facts first, then features
        fact_val = facts.get(fact_name) if facts and fact_name in facts else None
        if fact_val is None:
            fact_val = features.get(fact_name) if features and fact_name in features else None

        # Handle is_missing: for ALL OTHER operators, if fact value is None -> return False
        # Including neq and not_in! A surrounding `not` then flips False to True.
        if is_missing(fact_val):
            return False

        # Get op and value from the full condition dict
        if condition_op is None or condition_value is None:
            return False

        op = condition_op
        v = condition_value

        # Type-specific operator handling
        if op == "eq":
            return strict_eq(fact_val, v)

        if op == "neq":
            # If fact_val and v are different types (or bool mismatch), return False
            if isinstance(fact_val, bool) != isinstance(v, bool):
                return False
            if type(fact_val) is not type(v):
                return False
            return fact_val != v

        if op in ("gt", "gte", "lt", "lte"):
            # Both MUST be strict ints; else False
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
            # v must be a list
            if not isinstance(v, list):
                return False
            # Empty list -> False
            if not v:
                return False
            return any(strict_eq(fact_val, elem) for elem in v)

        if op == "not_in":
            # v must be a list
            if not isinstance(v, list):
                return False
            # Empty list -> True
            if not v:
                return True
            # all(not strict_eq(fact_val, elem) for elem in v)
            # elements of different types never equal fact_val
            return all(
                not strict_eq(fact_val, elem)
                for elem in v
            )

        if op == "contains_any":
            # fact_val must be str, v must be list of str
            if not isinstance(fact_val, str):
                return False
            if not isinstance(v, list):
                return False
            # Empty list -> False
            if not v:
                return False
            # Normalize both fact_val and each element with NFC, lowercase
            norm_fact = unicodedata.normalize("NFC", fact_val).lower()
            for elem in v:
                if not isinstance(elem, str):
                    continue  # skip non-str elements
                norm_elem = unicodedata.normalize("NFC", elem).lower()
                # Return True if any element is a substring of normalized fact_val
                if norm_elem in norm_fact:
                    return True
            return False

        # Unknown operator -> False
        return False

    # Unknown top-level key -> False
    return False


# ──────────────────────────────────────────────────────────────────────
# Rule AST evaluation helpers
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

    top_key = next(iter(condition.keys()))
    top_val = condition[top_key]

    if top_key == "fact":
        fact_name = top_val  # the fact/feature name string
        if "." in fact_name:
            if fact_name.startswith("f."):
                features_ref.add(fact_name)
            else:
                facts_ref.add(fact_name)
        else:
            # Single field - default to facts
            facts_ref.add(fact_name)

    elif top_key == "all":
        for item in top_val:
            if isinstance(item, dict):
                _f, _ff = collect_referenced_facts_and_features(item, facts_ref, features_ref)
                facts_ref.update(_f)
                features_ref.update(_ff)

    elif top_key == "any":
        for item in top_val:
            if isinstance(item, dict):
                _f, _ff = collect_referenced_facts_and_features(item, facts_ref, features_ref)
                facts_ref.update(_f)
                features_ref.update(_ff)

    elif top_key == "not":
        if isinstance(top_val, dict):
            _f, _ff = collect_referenced_facts_and_features(top_val, facts_ref, features_ref)
            facts_ref.update(_f)
            features_ref.update(_ff)

    return facts_ref, features_ref


def compile_rule(rule_dict: dict) -> dict:
    """
    Validate and normalize a rule dict.
    Returns the compiled rule.
    """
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
    then_freeze = then.get("freeze", False) if isinstance(then, dict) else False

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
            "freeze": bool(then_freeze),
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

    # ── Non-money event processing ──────────────────────────────────

    def process_non_money_event(self, event_type: str) -> dict:
        """Process non-money events: return ACK."""
        if event_type in ("SESSION_START", "SESSION_END", "RULES_UPDATE",
                          "LOGIN", "DEVICE_CHANGE", "SIM_SWAP", "PASSWORD_RESET",
                          "BENEFICIARY_ADD", "ANALYST_VERDICT"):
            return {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}
        return {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}

    # ── Money-in events ─────────────────────────────────────────────

    def process_money_in(self, event: dict) -> dict:
        """Money-in: SALARY_CREDIT, REMITTANCE_IN - credit amount even if frozen."""
        account_id = event.get("account_id", "")
        amount = event.get("amount", 0)

        if account_id not in self.session.balances:
            self.session.balances[account_id] = 0
        self.session.balances[account_id] += amount

        new_bal = self.session.balances[account_id]
        return {
            "decision": "APPROVE",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
            "balance_after": new_bal,
            "explanation": "Money credited.",
        }

    # ── Frozen account check ────────────────────────────────────────

    def check_frozen(self, account_id: str, amount: int, event: dict) -> Optional[dict]:
        """Step 2: Frozen account -> DECLINE with ACCOUNT_FROZEN."""
        if account_id in self.session.frozen_accounts:
            new_bal = self.session.balances.get(account_id, 0)
            return {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": new_bal,
                "explanation": "Declined because account is frozen.",
            }
        return None

    # ── Insufficient funds check ────────────────────────────────────

    def check_insufficient_funds(self, account_id: str, amount: int, event: dict) -> Optional[dict]:
        """Step 3: balance < amount -> DECLINE with INSUFFICIENT_FUNDS."""
        current_bal = self.session.balances.get(account_id, 0)
        if current_bal < amount:
            return {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": current_bal,
                "explanation": "Declined due to insufficient funds.",
            }
        return None

    # ── Rule engine ─────────────────────────────────────────────────

    def run_rule_engine(self, event: dict, enabled_rules: List[dict]) -> dict:
        """
        Step 4: Run compiled rules against the event.
        Returns dict with decision, reason_codes, matched_rules, should_freeze, facts.
        """
        # 1. Collect all fact/feature names referenced in enabled rules' when trees
        facts_ref: Set[str] = set()
        features_ref: Set[str] = set()
        for rule in enabled_rules:
            compiled = compile_rule(rule)
            cf, ffs = collect_referenced_facts_and_features(compiled["when"], set(), set())
            facts_ref.update(cf)
            features_ref.update(ffs)

        # 2. Compute all referenced facts and features
        from app.features import VALID_BUILTIN_FACTS, VALID_FEATURES

        # Initialize facts dict
        facts: Dict[str, Any] = {fn: None for fn in VALID_BUILTIN_FACTS}

        # Populate facts from event data
        ts = event.get("ts", "")
        if ts:
            from app.features import to_dhaka_ts, dhaka_date, date as dt_date
            dt = to_dhaka_ts(ts)
            facts["txn.hour"] = dt.hour

            # counterparty.first_seen_days
            cp = event.get("counterparty", {})
            cp_first_seen = cp.get("first_seen")
            if cp_first_seen:
                event_date = dhaka_date(ts).date()
                try:
                    first_date = dt_date.fromisoformat(cp_first_seen)
                    facts["counterparty.first_seen_days"] = (event_date - first_date).days
                except (ValueError, AttributeError):
                    facts["counterparty.first_seen_days"] = None

            # counterparty.confirmed_fraud
            cp_acc_id = cp.get("account_id") if cp else None
            facts["counterparty.confirmed_fraud"] = cp_acc_id in self.session.confirmed_fraud_payees if cp_acc_id else False

            # counterparty.is_new
            facts["counterparty.is_new"] = cp_first_seen is None

        # Initialize features dict
        features: Dict[str, Any] = {fn: None for fn in VALID_FEATURES}

        # 3. Evaluate all enabled rules in priority order
        sorted_rules = sorted(
            [r for r in enabled_rules if r.get("enabled", True)],
            key=lambda r: (r.get("priority", 0), r.get("id", ""))
        )

        matched_rules: List[dict] = []
        decisions: List[dict] = []

        for rule in sorted_rules:
            compiled = compile_rule(rule)
            condition_met = eval_condition(compiled["when"], facts, features)

            if condition_met:
                matched_rules.append(compiled)
                decision_info = compiled["then"]
                decisions.append(decision_info)

                if compiled.get("stop", False):
                    break

        # 4. Final decision & reasons
        if not decisions:
            final_decision = "APPROVE"
            reason_codes = ["NONE"]
        else:
            decision_order = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}
            best_decision = max(decisions, key=lambda d: decision_order.get(d.get("decision", "APPROVE"), 0))
            final_decision = best_decision.get("decision", "APPROVE")

            # Collect reason codes in evaluation order, deduplicating
            reason_codes = []
            seen = set()
            for d in decisions:
                r = d.get("reason", "NONE")
                if r not in seen:
                    seen.add(r)
                    reason_codes.append(r)

            if not any(c != "NONE" for c in reason_codes):
                reason_codes = ["NONE"]

        # 5. Hold capacity check (will be integrated in pipeline)
        should_freeze = False
        if final_decision == "DECLINE":
            for rule_comp in matched_rules:
                if rule_comp.get("then", {}).get("freeze", False):
                    should_freeze = True
                    break

        actions: List[dict] = []
        if final_decision == "DECLINE" and should_freeze:
            actions = [{"type": "FREEZE", "account_id": event.get("account_id", "")}]
            self.session.frozen_accounts.add(event.get("account_id", ""))

        # 6 & 7 returned together in pipeline

        return {
            "decision": final_decision,
            "reason_codes": reason_codes,
            "matched_rules": [r["id"] for r in matched_rules],
            "should_freeze": should_freeze,
            "actions": actions,
            "facts": facts,
        }

    # ── Main 7-step pipeline ────────────────────────────────────────

    def run_pipeline(self, event: dict, enabled_rules: List[dict]) -> dict:
        """
        Execute the exact 7-step bank decision pipeline for money events.
        """
        account_id = event.get("account_id", "")
        amount = event.get("amount", 0)
        event_type = event.get("type", "")
        rail = event.get("rail", "")
        cp_account_id = event.get("counterparty", {}).get("account_id", "") if event.get("counterparty") else ""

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
        engine_result = self.run_rule_engine(event, enabled_rules)

        # Step 5: Hold capacity
        from app.features import to_dhaka_ts
        dt = to_dhaka_ts(event.get("ts", ""))
        bucket = (dt.year, dt.month, dt.day, dt.hour)

        if engine_result["decision"] == "HOLD":
            holds = self.session.holds_per_hour.get(bucket, 0)
            hold_capacity = self.session.config.get("hold_capacity_per_hour", 0) if self.session.config else 0
            if holds >= hold_capacity:
                engine_result["decision"] = "APPROVE"
                engine_result["reason_codes"] = ["HOLD_CAPACITY_EXCEEDED"]
            else:
                self.session.holds_per_hour[bucket] = self.session.holds_per_hour.get(bucket, 0) + 1

        # Step 6: Freeze
        if engine_result["decision"] == "DECLINE" and engine_result.get("should_freeze", False):
            freeze_actions = [{"type": "FREEZE", "account_id": account_id}]
            self.session.frozen_accounts.add(account_id)
        else:
            freeze_actions = engine_result.get("actions", [])

        # Step 7: Apply money & store
        decision = engine_result["decision"]
        balance_after = self.session.balances.get(account_id, 0)

        if decision == "APPROVE":
            self.session.balances[account_id] = balance_after - amount
            if rail == "INTERNAL" and cp_account_id:
                if cp_account_id not in self.session.balances:
                    self.session.balances[cp_account_id] = 0
                self.session.balances[cp_account_id] += amount

        elif decision == "HOLD":
            hold_seq = self.session.next_seq - 1
            self.session.open_holds[hold_seq] = {
                "account_id": account_id,
                "amount": amount,
                "rail": rail,
                "counterparty_account_id": cp_account_id,
            }
            balance_after = self.session.balances.get(account_id, 0) - amount

        elif decision == "DECLINE":
            balance_after = self.session.balances.get(account_id, 0)

        # Append to history
        self.session.history.append({
            "type": event_type,
            "seq": event["seq"],
            "account_id": account_id,
            "amount": amount,
            "decision": decision,
        })

        # Build explanation
        reason_str = ", ".join(engine_result.get("reason_codes", ["NONE"]))
        matched_str = ", ".join(engine_result.get("matched_rules", [])) or "none"
        facts_str = str(engine_result.get("facts", {}))[:200]

        explanation_parts = [f"decision={decision}", f"reason_codes=[{reason_str}]", f"matched_rules=[{matched_str}]"]
        if engine_result.get("facts"):
            explanation_parts.append(f"facts={facts_str}")
        if freeze_actions:
            action_str = ", ".join(a.get("type", "") for a in freeze_actions)
            explanation_parts.append(f"actions=[{action_str}]")

        explanation = " | ".join(explanation_parts)

        return {
            "decision": decision,
            "reason_codes": engine_result.get("reason_codes", ["NONE"]),
            "matched_rules": engine_result.get("matched_rules", []),
            "actions": freeze_actions,
            "balance_after": balance_after,
            "facts": engine_result.get("facts", {}),
            "explanation": explanation,
        }


# ──────────────────────────────────────────────────────────────────────
# ANALYST_VERDICT Mechanics
# ──────────────────────────────────────────────────────────────────────

def process_analyst_verdict(session, ref_seq: int, verdict: str) -> dict:
    """
    Process ANALYST_VERDICT(ref_seq, verdict).
    """
    ref_event = session.events_by_seq.get(ref_seq)

    if ref_seq in session.open_holds:
        hold = session.open_holds.pop(ref_seq)

        if verdict == "FRAUD":
            acc_id = hold.get("account_id", "")
            if acc_id not in session.balances:
                session.balances[acc_id] = 0
            session.balances[acc_id] += hold.get("amount", 0)

        if verdict == "LEGIT" and hold.get("rail") == "INTERNAL":
            cp_id = hold.get("counterparty_account_id", "")
            if cp_id not in session.balances:
                session.balances[cp_id] = 0
            session.balances[cp_id] += hold.get("amount", 0)

    # Independently: if ref_event is TRANSFER and verdict == FRAUD
    if ref_event and ref_event.get("type") == "TRANSFER" and verdict == "FRAUD":
        cp_acc = ref_event.get("counterparty", {}).get("account_id")
        if cp_acc:
            session.confirmed_fraud_payees.add(cp_acc)

    # Append to history
    session.history.append({
        "type": "ANALYST_VERDICT",
        "seq": ref_seq,
        "verdict": verdict,
    })

    return {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }