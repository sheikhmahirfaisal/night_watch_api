import json
import re
from datetime import datetime
from typing import Any, Iterable, Optional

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

MONEY_OUT_EVENT_TYPES = frozenset({
    "TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"
})

MONEY_IN_EVENT_TYPES = frozenset({
    "SALARY_CREDIT", "REMITTANCE_IN"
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
    """Validate YYYY-MM-DDTHH:MM:SS+06:00 timestamp format and calendar validity."""
    if not TIMESTAMP_PATTERN.match(ts):
        return False
    try:
        datetime.fromisoformat(ts)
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


def _require_fields(obj: dict, fields: Iterable[str], prefix: str = "") -> Optional[str]:
    """Return MISSING_FIELD error if any required field is absent or null."""
    for f in fields:
        if f not in obj or obj[f] is None:
            return f"MISSING_FIELD: {prefix}{f}"
    return None


# ──────────────────────────────────────────────────────────────────────
# Customer validation
# ──────────────────────────────────────────────────────────────────────
REQUIRED_CUSTOMER_FIELDS = (
    "id", "segment", "age_band", "account_age_days",
    "last_active_days", "avg_monthly_out", "home_geo"
)


def validate_customer(customer: Any, path: str = "customer") -> Optional[str]:
    """Validate customer block. Returns error code or None."""
    if not isinstance(customer, dict):
        return f"INVALID_FIELD: {path} must be an object"

    err = _require_fields(customer, REQUIRED_CUSTOMER_FIELDS, f"{path}.")
    if err:
        return err

    if not isinstance(customer["id"], str):
        return f"INVALID_FIELD: {path}.id must be string"

    if not isinstance(customer["segment"], str) or customer["segment"] not in VALID_SEGMENTS:
        return f"INVALID_FIELD: {path}.segment"

    if not isinstance(customer["age_band"], str) or customer["age_band"] not in VALID_AGE_BANDS:
        return f"INVALID_FIELD: {path}.age_band"

    for field in ("account_age_days", "last_active_days", "avg_monthly_out"):
        if not is_strict_int(customer[field]) or customer[field] < 0:
            return f"INVALID_FIELD: {path}.{field}"

    if not isinstance(customer["home_geo"], str):
        return f"INVALID_FIELD: {path}.home_geo"

    return None


# ──────────────────────────────────────────────────────────────────────
# Counterparty validation
# ──────────────────────────────────────────────────────────────────────
REQUIRED_COUNTERPARTY_NON_NULL = ("account_id", "bank", "name")


def validate_counterparty(cp: Any, path: str = "counterparty") -> Optional[str]:
    """Validate counterparty block. Returns error code or None."""
    if not isinstance(cp, dict):
        return f"INVALID_FIELD: {path} must be an object"

    err = _require_fields(cp, REQUIRED_COUNTERPARTY_NON_NULL, f"{path}.")
    if err:
        return err

    # first_seen key is required, though its value may be null
    if "first_seen" not in cp:
        return f"MISSING_FIELD: {path}.first_seen"

    if not isinstance(cp["account_id"], str):
        return f"INVALID_FIELD: {path}.account_id"

    if not isinstance(cp["bank"], str):
        return f"INVALID_FIELD: {path}.bank"

    if not isinstance(cp["name"], str):
        return f"INVALID_FIELD: {path}.name"

    fs = cp["first_seen"]
    if fs is not None:
        if not isinstance(fs, str) or not validate_date(fs):
            return f"INVALID_FIELD: {path}.first_seen"

    return None


# ──────────────────────────────────────────────────────────────────────
# Merchant validation
# ──────────────────────────────────────────────────────────────────────
REQUIRED_MERCHANT_FIELDS = ("id", "category", "country")


def validate_merchant(merchant: Any, path: str = "merchant") -> Optional[str]:
    """Validate merchant block. Returns error code or None."""
    if not isinstance(merchant, dict):
        return f"INVALID_FIELD: {path} must be an object"

    err = _require_fields(merchant, REQUIRED_MERCHANT_FIELDS, f"{path}.")
    if err:
        return err

    for field in REQUIRED_MERCHANT_FIELDS:
        if not isinstance(merchant[field], str):
            return f"INVALID_FIELD: {path}.{field}"

    return None


# ──────────────────────────────────────────────────────────────────────
# Beneficiary validation
# ──────────────────────────────────────────────────────────────────────
REQUIRED_BENEFICIARY_FIELDS = ("account_id", "bank", "name")


def validate_beneficiary(ben: Any, path: str = "beneficiary") -> Optional[str]:
    """Validate beneficiary block. Returns error code or None."""
    if not isinstance(ben, dict):
        return f"INVALID_FIELD: {path} must be an object"

    err = _require_fields(ben, REQUIRED_BENEFICIARY_FIELDS, f"{path}.")
    if err:
        return err

    for field in REQUIRED_BENEFICIARY_FIELDS:
        if not isinstance(ben[field], str):
            return f"INVALID_FIELD: {path}.{field}"

    return None


# ──────────────────────────────────────────────────────────────────────
# Config validation
# ──────────────────────────────────────────────────────────────────────
REQUIRED_CONFIG_FIELDS = (
    "night_start", "night_end", "hold_capacity_per_hour",
    "gap_timeout_ms", "accounts", "rules"
)


def validate_config(config: Any, path: str = "config") -> Optional[str]:
    """Validate config block. Returns error code or None."""
    if not isinstance(config, dict):
        return f"INVALID_FIELD: {path} must be an object"

    err = _require_fields(config, REQUIRED_CONFIG_FIELDS, f"{path}.")
    if err:
        return err

    for field in ("night_start", "night_end"):
        val = config[field]
        if not isinstance(val, str) or not validate_timestamp(val):
            return f"INVALID_FIELD: {path}.{field}"

    for field in ("hold_capacity_per_hour", "gap_timeout_ms"):
        if not is_strict_int(config[field]) or config[field] < 0:
            return f"INVALID_FIELD: {path}.{field}"

    accounts = config["accounts"]
    if not isinstance(accounts, list):
        return f"INVALID_FIELD: {path}.accounts must be array"

    for i, acc in enumerate(accounts):
        if not isinstance(acc, dict):
            return f"INVALID_FIELD: {path}.accounts[{i}] must be object"
        acc_err = _require_fields(acc, ("account_id", "customer_id", "balance"), f"{path}.accounts[{i}].")
        if acc_err:
            return acc_err
        for field in ("account_id", "customer_id"):
            if not isinstance(acc[field], str):
                return f"INVALID_FIELD: {path}.accounts[{i}].{field}"
        if not is_strict_int(acc["balance"]) or acc["balance"] < 0:
            return f"INVALID_FIELD: {path}.accounts[{i}].balance"

    if not isinstance(config["rules"], dict):
        return f"INVALID_FIELD: {path}.rules"

    return None


# ──────────────────────────────────────────────────────────────────────
# Main event validation
# ──────────────────────────────────────────────────────────────────────
ENVELOPE_REQUIRED = ("session_id", "seq", "type", "ts", "received_at")


def validate_envelope(payload: Any) -> Optional[str]:
    """Validate envelope fields. Returns error code or None."""
    if not isinstance(payload, dict):
        return "MALFORMED_JSON"

    err = _require_fields(payload, ENVELOPE_REQUIRED)
    if err:
        return err

    if not isinstance(payload["session_id"], str):
        return "INVALID_FIELD: session_id"

    seq = payload["seq"]
    if not is_strict_int(seq) or seq < 1:
        return "INVALID_FIELD: seq"

    type_val = payload["type"]
    if not isinstance(type_val, str):
        return "INVALID_FIELD: type"
    if type_val not in VALID_EVENT_TYPES:
        return "UNKNOWN_TYPE"

    for field in ("ts", "received_at"):
        val = payload[field]
        if not isinstance(val, str) or not validate_timestamp(val):
            return f"INVALID_FIELD: {field}"

    return None


def _validate_str_fields(payload: dict, fields: Iterable[str]) -> Optional[str]:
    for field in fields:
        if not isinstance(payload[field], str):
            return f"INVALID_FIELD: {field}"
    return None


def validate_event_specific(payload: dict) -> Optional[str]:
    """Validate event-type-specific fields. Returns error code or None."""
    type_val = payload["type"]

    if type_val == "SESSION_START":
        err = _require_fields(payload, ("config",))
        if err:
            return err
        return validate_config(payload["config"])

    if type_val == "SESSION_END":
        return None

    if type_val == "RULES_UPDATE":
        err = _require_fields(payload, ("rules",))
        if err:
            return err
        if not isinstance(payload["rules"], dict):
            return "INVALID_FIELD: rules"
        return None

    if type_val == "LOGIN":
        err = _require_fields(payload, ("customer", "device_id", "geo", "success"))
        if err:
            return err
        err = validate_customer(payload["customer"])
        if err:
            return err
        err = _validate_str_fields(payload, ("device_id", "geo"))
        if err:
            return err
        if not is_strict_bool(payload["success"]):
            return "INVALID_FIELD: success"
        return None

    if type_val == "DEVICE_CHANGE":
        err = _require_fields(payload, ("customer", "old_device_id", "new_device_id"))
        if err:
            return err
        err = validate_customer(payload["customer"])
        if err:
            return err
        return _validate_str_fields(payload, ("old_device_id", "new_device_id"))

    if type_val == "SIM_SWAP":
        err = _require_fields(payload, ("customer",))
        if err:
            return err
        return validate_customer(payload["customer"])

    if type_val == "PASSWORD_RESET":
        err = _require_fields(payload, ("customer", "device_id", "method"))
        if err:
            return err
        err = validate_customer(payload["customer"])
        if err:
            return err
        return _validate_str_fields(payload, ("device_id", "method"))

    if type_val == "BENEFICIARY_ADD":
        err = _require_fields(payload, ("customer", "beneficiary"))
        if err:
            return err
        err = validate_customer(payload["customer"])
        if err:
            return err
        return validate_beneficiary(payload["beneficiary"])

    if type_val == "ANALYST_VERDICT":
        err = _require_fields(payload, ("ref_seq", "verdict"))
        if err:
            return err
        ref_seq = payload["ref_seq"]
        if not is_strict_int(ref_seq) or ref_seq < 1:
            return "INVALID_FIELD: ref_seq"
        if not isinstance(payload["verdict"], str) or payload["verdict"] not in VALID_VERDICTS:
            return "INVALID_FIELD: verdict"
        return None

    if type_val == "SALARY_CREDIT":
        err = _require_fields(payload, ("customer", "account_id", "amount", "source"))
        if err:
            return err
        err = validate_customer(payload["customer"])
        if err:
            return err
        err = _validate_str_fields(payload, ("account_id", "source"))
        if err:
            return err
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
        return None

    if type_val == "REMITTANCE_IN":
        err = _require_fields(payload, ("customer", "account_id", "amount", "source_country"))
        if err:
            return err
        err = validate_customer(payload["customer"])
        if err:
            return err
        err = _validate_str_fields(payload, ("account_id", "source_country"))
        if err:
            return err
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
        return None

    if type_val == "TRANSFER":
        err = _require_fields(payload, ("customer", "account_id", "amount", "rail", "device_id", "geo", "counterparty"))
        if err:
            return err
        err = validate_customer(payload["customer"])
        if err:
            return err
        err = _validate_str_fields(payload, ("account_id", "device_id", "geo"))
        if err:
            return err
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
        if not isinstance(payload["rail"], str) or payload["rail"] not in VALID_RAILS:
            return "INVALID_FIELD: rail"
        err = validate_counterparty(payload["counterparty"])
        if err:
            return err
        if "memo" in payload and payload["memo"] is not None and not isinstance(payload["memo"], str):
            return "INVALID_FIELD: memo"
        return None

    if type_val == "MFS_CASHOUT":
        err = _require_fields(payload, ("customer", "account_id", "amount", "agent_id", "geo"))
        if err:
            return err
        err = validate_customer(payload["customer"])
        if err:
            return err
        err = _validate_str_fields(payload, ("account_id", "agent_id", "geo"))
        if err:
            return err
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
        if "memo" in payload and payload["memo"] is not None and not isinstance(payload["memo"], str):
            return "INVALID_FIELD: memo"
        return None

    if type_val == "CARD_TXN":
        err = _require_fields(payload, ("customer", "account_id", "amount", "card_id", "merchant", "entry_mode"))
        if err:
            return err
        err = validate_customer(payload["customer"])
        if err:
            return err
        err = _validate_str_fields(payload, ("account_id", "card_id"))
        if err:
            return err
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
        err = validate_merchant(payload["merchant"])
        if err:
            return err
        if not isinstance(payload["entry_mode"], str) or payload["entry_mode"] not in VALID_ENTRY_MODES:
            return "INVALID_FIELD: entry_mode"
        return None

    if type_val == "BILL_PAY":
        err = _require_fields(payload, ("customer", "account_id", "amount", "biller_category"))
        if err:
            return err
        err = validate_customer(payload["customer"])
        if err:
            return err
        err = _validate_str_fields(payload, ("account_id", "biller_category"))
        if err:
            return err
        if not is_strict_int(payload["amount"]) or payload["amount"] <= 0:
            return "INVALID_FIELD: amount"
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

    if type_val == "TRANSFER" and payload.get("rail") == "INTERNAL":
        cp = payload.get("counterparty")
        cp_account_id = cp.get("account_id") if isinstance(cp, dict) else None
        if not isinstance(cp_account_id, str) or cp_account_id not in valid_account_ids:
            return "UNKNOWN_ACCOUNT"

    return None
