import json
import re
from datetime import datetime
from typing import Any, Optional

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────
VALID_EVENT_TYPES = frozenset({
    "SESSION_START", "SESSION_END", "RULES_UPDATE", "LOGIN", "DEVICE_CHANGE",
    "SIM_SWAP", "PASSWORD_RESET", "BENEFICIARY_ADD", "TRANSFER", "MFS_CASHOUT",
    "CARD_TXN", "BILL_PAY", "SALARY_CREDIT", "REMITTANCE_IN", "ANALYST_VERDICT"
})

MONEY_EVENT_TYPES = frozenset({
    "TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY", "SALARY_CREDIT", "REMITTANCE_IN"
})

VALID_RAILS = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})
VALID_ENTRY_MODES = frozenset({"ONLINE", "POS"})
VALID_VERDICTS = frozenset({"FRAUD", "LEGIT"})
VALID_SEGMENTS = frozenset({"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"})
VALID_AGE_BANDS = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})

TIMESTAMP_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────
def is_strict_int(v: Any) -> bool:
    """Check if value is a strict int (not bool)."""
    return isinstance(v, int) and not isinstance(v, bool)

def is_strict_bool(v: Any) -> bool:
    """Check if value is a strict bool."""
    return isinstance(v, bool)

def validate_timestamp(ts: str) -> bool:
    """Validate timestamp format and calendar validity."""
    if not TIMESTAMP_PATTERN.match(ts):
        return False
    try:
        datetime.fromisoformat(ts.replace("+06:00", "+06:00"))
        return True
    except ValueError:
        return False

def validate_date(date_str: str) -> bool:
    """Validate YYYY-MM-DD date format and calendar validity."""
    if not DATE_PATTERN.match(date_str):
        return False
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
        return True
    except ValueError:
        return False

def canonical_json(obj: dict) -> str:
    """Return canonical JSON string for payload comparison."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))

# ──────────────────────────────────────────────────────────────────────
# Customer validation
# ──────────────────────────────────────────────────────────────────────
REQUIRED_CUSTOMER_FIELDS = frozenset({
    "id", "segment", "age_band", "account_age_days",
    "last_active_days", "avg_monthly_out", "home_geo"
})

def validate_customer(customer: dict, path: str = "customer") -> Optional[str]:
    """Validate customer block. Returns error code or None."""
    if not isinstance(customer, dict):
        return f"INVALID_FIELD: {path} must be an object"

    missing = REQUIRED_CUSTOMER_FIELDS - customer.keys()
    if missing:
        return f"MISSING_FIELD: {path}.{missing.pop()}"

    if not isinstance(customer["id"], str):
        return f"INVALID_FIELD: {path}.id must be string"

    if customer["segment"] not in VALID_SEGMENTS:
        return f"INVALID_FIELD: {path}.segment"

    if customer["age_band"] not in VALID_AGE_BANDS:
        return f"INVALID_FIELD: {path}.age_band"

    for field in ("account_age_days", "last_active_days", "avg_monthly_out"):
        if not is_strict_int(customer.get(field)) or customer[field] < 0:
            return f"INVALID_FIELD: {path}.{field}"

    if not isinstance(customer.get("home_geo"), str):
        return f"INVALID_FIELD: {path}.home_geo"

    return None

# ──────────────────────────────────────────────────────────────────────
# Counterparty validation
# ──────────────────────────────────────────────────────────────────────
REQUIRED_COUNTERPARTY_FIELDS = frozenset({"account_id", "bank", "name", "first_seen"})

def validate_counterparty(cp: dict, path: str = "counterparty") -> Optional[str]:
    """Validate counterparty block. Returns error code or None."""
    if not isinstance(cp, dict):
        return f"INVALID_FIELD: {path} must be an object"

    missing = REQUIRED_COUNTERPARTY_FIELDS - cp.keys()
    if missing:
        return f"MISSING_FIELD: {path}.{missing.pop()}"

    if not isinstance(cp["account_id"], str):
        return f"INVALID_FIELD: {path}.account_id"

    if not isinstance(cp["bank"], str):
        return f"INVALID_FIELD: {path}.bank"

    if not isinstance(cp["name"], str):
        return f"INVALID_FIELD: {path}.name"

    # first_seen can be null or valid date
    fs = cp["first_seen"]
    if fs is not None:
        if not isinstance(fs, str) or not validate_date(fs):
            return f"INVALID_FIELD: {path}.first_seen"

    return None

# ──────────────────────────────────────────────────────────────────────
# Merchant validation
# ──────────────────────────────────────────────────────────────────────
REQUIRED_MERCHANT_FIELDS = frozenset({"id", "category", "country"})

def validate_merchant(merchant: dict, path: str = "merchant") -> Optional[str]:
    """Validate merchant block. Returns error code or None."""
    if not isinstance(merchant, dict):
        return f"INVALID_FIELD: {path} must be an object"

    missing = REQUIRED_MERCHANT_FIELDS - merchant.keys()
    if missing:
        return f"MISSING_FIELD: {path}.{missing.pop()}"

    for field in REQUIRED_MERCHANT_FIELDS:
        if not isinstance(merchant.get(field), str):
            return f"INVALID_FIELD: {path}.{field}"

    return None

# ──────────────────────────────────────────────────────────────────────
# Beneficiary validation
# ──────────────────────────────────────────────────────────────────────
REQUIRED_BENEFICIARY_FIELDS = frozenset({"account_id", "bank", "name"})

def validate_beneficiary(ben: dict, path: str = "beneficiary") -> Optional[str]:
    """Validate beneficiary block. Returns error code or None."""
    if not isinstance(ben, dict):
        return f"INVALID_FIELD: {path} must be an object"

    missing = REQUIRED_BENEFICIARY_FIELDS - ben.keys()
    if missing:
        return f"MISSING_FIELD: {path}.{missing.pop()}"

    for field in REQUIRED_BENEFICIARY_FIELDS:
        if not isinstance(ben.get(field), str):
            return f"INVALID_FIELD: {path}.{field}"

    return None

# ──────────────────────────────────────────────────────────────────────
# Config validation
# ──────────────────────────────────────────────────────────────────────
REQUIRED_CONFIG_FIELDS = frozenset({
    "night_start", "night_end", "hold_capacity_per_hour",
    "gap_timeout_ms", "accounts", "rules"
})

def validate_config(config: dict, path: str = "config") -> Optional[str]:
    """Validate config block. Returns error code or None."""
    if not isinstance(config, dict):
        return f"INVALID_FIELD: {path} must be an object"

    missing = REQUIRED_CONFIG_FIELDS - config.keys()
    if missing:
        return f"MISSING_FIELD: {path}.{missing.pop()}"

    # night_start, night_end: timestamp format
    for field in ("night_start", "night_end"):
        val = config.get(field)
        if not isinstance(val, str) or not validate_timestamp(val):
            return f"INVALID_FIELD: {path}.{field}"

    # hold_capacity_per_hour, gap_timeout_ms: strict int >= 0
    for field in ("hold_capacity_per_hour", "gap_timeout_ms"):
        if not is_strict_int(config.get(field)) or config[field] < 0:
            return f"INVALID_FIELD: {path}.{field}"

    # accounts: list of objects with account_id, customer_id, balance
    accounts = config.get("accounts")
    if not isinstance(accounts, list):
        return f"INVALID_FIELD: {path}.accounts must be array"

    for i, acc in enumerate(accounts):
        if not isinstance(acc, dict):
            return f"INVALID_FIELD: {path}.accounts[{i}] must be object"
        for field in ("account_id", "customer_id"):
            if not isinstance(acc.get(field), str):
                return f"INVALID_FIELD: {path}.accounts[{i}].{field}"
        if not is_strict_int(acc.get("balance")) or acc["balance"] < 0:
            return f"INVALID_FIELD: {path}.accounts[{i}].balance"

    # rules: just needs to be valid JSON (will be compiled later)
    if config.get("rules") is None:
        return f"MISSING_FIELD: {path}.rules"

    return None

# ──────────────────────────────────────────────────────────────────────
# Main event validation
# ──────────────────────────────────────────────────────────────────────
ENVELOPE_REQUIRED = frozenset({"session_id", "seq", "type", "ts", "received_at"})

def validate_envelope(payload: dict) -> Optional[str]:
    """Validate envelope fields. Returns error code or None."""
    if not isinstance(payload, dict):
        return "MALFORMED_JSON"

    missing = ENVELOPE_REQUIRED - payload.keys()
    if missing:
        return f"MISSING_FIELD: {missing.pop()}"

    # session_id
    if not isinstance(payload.get("session_id"), str):
        return "INVALID_FIELD: session_id"

    # seq: strict int >= 1
    seq = payload.get("seq")
    if not is_strict_int(seq) or seq < 1:
        return "INVALID_FIELD: seq"

    # type
    type_val = payload.get("type")
    if not isinstance(type_val, str):
        return "INVALID_FIELD: type"
    if type_val not in VALID_EVENT_TYPES:
        return "UNKNOWN_TYPE"

    # ts, received_at: timestamp format
    for field in ("ts", "received_at"):
        val = payload.get(field)
        if not isinstance(val, str) or not validate_timestamp(val):
            return f"INVALID_FIELD: {field}"

    return None

def validate_event_specific(payload: dict) -> Optional[str]:
    """Validate event-type-specific fields. Returns error code or None."""
    type_val = payload["type"]

    # SESSION_START: config
    if type_val == "SESSION_START":
        if "config" not in payload or payload["config"] is None:
            return "MISSING_FIELD: config"
        return validate_config(payload["config"])

    # SESSION_END: envelope only (no extra required fields)
    if type_val == "SESSION_END":
        return None

    # RULES_UPDATE: rules
    if type_val == "RULES_UPDATE":
        if "rules" not in payload or payload["rules"] is None:
            return "MISSING_FIELD: rules"
        return None

    # LOGIN: customer, device_id, geo, success
    if type_val == "LOGIN":
        for field in ("customer", "device_id", "geo", "success"):
            if field not in payload or payload[field] is None:
                return f"MISSING_FIELD: {field}"
        err = validate_customer(payload["customer"])
        if err:
            return err
        if not isinstance(payload["device_id"], str):
            return "INVALID_FIELD: device_id"
        if not isinstance(payload["geo"], str):
            return "INVALID_FIELD: geo"
        if not is_strict_bool(payload["success"]):
            return "INVALID_FIELD: success"
        return None

    # DEVICE_CHANGE: customer, old_device_id, new_device_id
    if type_val == "DEVICE_CHANGE":
        for field in ("customer", "old_device_id", "new_device_id"):
            if field not in payload or payload[field] is None:
                return f"MISSING_FIELD: {field}"
        err = validate_customer(payload["customer"])
        if err:
            return err
        if not isinstance(payload["old_device_id"], str):
            return "INVALID_FIELD: old_device_id"
        if not isinstance(payload["new_device_id"], str):
            return "INVALID_FIELD: new_device_id"
        return None

    # SIM_SWAP: customer
    if type_val == "SIM_SWAP":
        if "customer" not in payload or payload["customer"] is None:
            return "MISSING_FIELD: customer"
        return validate_customer(payload["customer"])

    # PASSWORD_RESET: customer, device_id, method
    if type_val == "PASSWORD_RESET":
        for field in ("customer", "device_id", "method"):
            if field not in payload or payload[field] is None:
                return f"MISSING_FIELD: {field}"
        err = validate_customer(payload["customer"])
        if err:
            return err
        if not isinstance(payload["device_id"], str):
            return "INVALID_FIELD: device_id"
        if not isinstance(payload["method"], str):
            return "INVALID_FIELD: method"
        return None

    # BENEFICIARY_ADD: customer, beneficiary
    if type_val == "BENEFICIARY_ADD":
        for field in ("customer", "beneficiary"):
            if field not in payload or payload[field] is None:
                return f"MISSING_FIELD: {field}"
        err = validate_customer(payload["customer"])
        if err:
            return err
        return validate_beneficiary(payload["beneficiary"])

    # ANALYST_VERDICT: ref_seq, verdict
    if type_val == "ANALYST_VERDICT":
        for field in ("ref_seq", "verdict"):
            if field not in payload or payload[field] is None:
                return f"MISSING_FIELD: {field}"
        ref_seq = payload["ref_seq"]
        if not is_strict_int(ref_seq) or ref_seq < 1:
            return "INVALID_FIELD: ref_seq"
        if payload["verdict"] not in VALID_VERDICTS:
            return "INVALID_FIELD: verdict"
        return None

    # SALARY_CREDIT: customer, account_id, amount, source
    if type_val == "SALARY_CREDIT":
        for field in ("customer", "account_id", "amount", "source"):
            if field not in payload or payload[field] is None:
                return f"MISSING_FIELD: {field}"
        err = validate_customer(payload["customer"])
        if err:
            return err
        if not isinstance(payload["account_id"], str):
            return "INVALID_FIELD: account_id"
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
        if not isinstance(payload["source"], str):
            return "INVALID_FIELD: source"
        return None

    # REMITTANCE_IN: customer, account_id, amount, source_country
    if type_val == "REMITTANCE_IN":
        for field in ("customer", "account_id", "amount", "source_country"):
            if field not in payload or payload[field] is None:
                return f"MISSING_FIELD: {field}"
        err = validate_customer(payload["customer"])
        if err:
            return err
        if not isinstance(payload["account_id"], str):
            return "INVALID_FIELD: account_id"
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
        if not isinstance(payload["source_country"], str):
            return "INVALID_FIELD: source_country"
        return None

    # TRANSFER: customer, account_id, amount, rail, device_id, geo, counterparty, memo(optional)
    if type_val == "TRANSFER":
        required = {"customer", "account_id", "amount", "rail", "device_id", "geo", "counterparty"}
        for field in required:
            if field not in payload or payload[field] is None:
                return f"MISSING_FIELD: {field}"
        err = validate_customer(payload["customer"])
        if err:
            return err
        if not isinstance(payload["account_id"], str):
            return "INVALID_FIELD: account_id"
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
        if payload["rail"] not in VALID_RAILS:
            return "INVALID_FIELD: rail"
        if not isinstance(payload["device_id"], str):
            return "INVALID_FIELD: device_id"
        if not isinstance(payload["geo"], str):
            return "INVALID_FIELD: geo"
        err = validate_counterparty(payload["counterparty"])
        if err:
            return err
        # memo optional
        if "memo" in payload and payload["memo"] is not None and not isinstance(payload["memo"], str):
            return "INVALID_FIELD: memo"
        return None

    # MFS_CASHOUT: customer, account_id, amount, agent_id, geo, memo(optional)
    if type_val == "MFS_CASHOUT":
        required = {"customer", "account_id", "amount", "agent_id", "geo"}
        for field in required:
            if field not in payload or payload[field] is None:
                return f"MISSING_FIELD: {field}"
        err = validate_customer(payload["customer"])
        if err:
            return err
        if not isinstance(payload["account_id"], str):
            return "INVALID_FIELD: account_id"
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
        if not isinstance(payload["agent_id"], str):
            return "INVALID_FIELD: agent_id"
        if not isinstance(payload["geo"], str):
            return "INVALID_FIELD: geo"
        if "memo" in payload and payload["memo"] is not None and not isinstance(payload["memo"], str):
            return "INVALID_FIELD: memo"
        return None

    # CARD_TXN: customer, account_id, amount, card_id, merchant, entry_mode
    if type_val == "CARD_TXN":
        required = {"customer", "account_id", "amount", "card_id", "merchant", "entry_mode"}
        for field in required:
            if field not in payload or payload[field] is None:
                return f"MISSING_FIELD: {field}"
        err = validate_customer(payload["customer"])
        if err:
            return err
        if not isinstance(payload["account_id"], str):
            return "INVALID_FIELD: account_id"
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
        if not isinstance(payload["card_id"], str):
            return "INVALID_FIELD: card_id"
        err = validate_merchant(payload["merchant"])
        if err:
            return err
        if payload["entry_mode"] not in VALID_ENTRY_MODES:
            return "INVALID_FIELD: entry_mode"
        return None

    # BILL_PAY: customer, account_id, amount, biller_category
    if type_val == "BILL_PAY":
        required = {"customer", "account_id", "amount", "biller_category"}
        for field in required:
            if field not in payload or payload[field] is None:
                return f"MISSING_FIELD: {field}"
        err = validate_customer(payload["customer"])
        if err:
            return err
        if not isinstance(payload["account_id"], str):
            return "INVALID_FIELD: account_id"
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
        if not isinstance(payload["biller_category"], str):
            return "INVALID_FIELD: biller_category"
        return None

    return None

def validate_payload(payload: dict) -> Optional[str]:
    """Full payload validation. Returns error code string or None if valid."""
    err = validate_envelope(payload)
    if err:
        return err
    return validate_event_specific(payload)

def check_money_event_accounts(payload: dict, valid_account_ids: set) -> Optional[str]:
    """Check account_id validity for money events. Returns error code or None."""
    type_val = payload["type"]
    if type_val not in MONEY_EVENT_TYPES:
        return None

    account_id = payload.get("account_id")
    if not isinstance(account_id, str) or account_id not in valid_account_ids:
        return "UNKNOWN_ACCOUNT"

    # For INTERNAL TRANSFER, also check counterparty.account_id
    if type_val == "TRANSFER" and payload.get("rail") == "INTERNAL":
        cp_account_id = payload.get("counterparty", {}).get("account_id")
        if not isinstance(cp_account_id, str) or cp_account_id not in valid_account_ids:
            return "UNKNOWN_ACCOUNT"

    return None