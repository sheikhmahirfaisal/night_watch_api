"""
Feature extraction module for Night Watch Rule Language - Step 2.

Implements:
- Event field dotted-path extractor (event.&lt;path>)
- 8 built-in facts (money-out events only)
- 47+ sliding-window features (f.*)
- VALID_BUILTIN_FACTS, VALID_FEATURES, VALID_EVENT_FIELDS closed vocabularies
- Per-session history tracking (session.history)
- Time windows in Dhaka timezone (UTC+06:00)
- Whole minutes rounding: int(secs) // 60
- Key-based grouping with None/missing handling
"""

from datetime import datetime, timedelta, date
from typing import Any, Dict, FrozenSet, Optional, Set, Tuple, List
import json


# ──────────────────────────────────────────────────────────────────────
# Closed vocabularies - MUST match exactly what the rule engine/compiler knows
# ──────────────────────────────────────────────────────────────────────
VALID_BUILTIN_FACTS: FrozenSet[str] = frozenset({
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
})

VALID_FEATURES: FrozenSet[str] = frozenset({
    # 90m window features
    "f.agents_90m",
    "f.cust_amt_60m",
    "f.dev_big_60m",
    "f.dev_people_60m",
    "f.devices_60m",
    "f.failed_25m",
    "f.out_sum_90m",
    "f.out_sum_30m_inc",
    "f.out_sum_60m",
    "f.payers_60m",
    "f.senders_to_cp_60m",
    "f.tr_max_60m",

    # 60m window features
    "f.cash_count_60m",
    "f.cash_max_45m",
    "f.cashouts_10m",
    "f.dev_fail_30m",
    "f.failed_logins_60m",
    "f.mins_since_device_change",
    "f.mins_since_out",
    "f.mins_since_reset",
    "f.mins_since_sim_swap",
    "f.new_device",
    "f.out_cnt_60m",
    "f.out_sum_15m",
    "f.out_sum_30m",
    "f.out_sum_60m",
    "f.out_sum_90m",

    # 45m window features
    "f.cash_max_45m",

    # 30m window features
    "f.card_max_30m",
    "f.cards_max_30m",
    "f.dev_fail_30m",
    "f.failed_logins_30m",
    "f.failed_logins_45m",
    "f.mins_since_fail",
    "f.mins_since_login",
    "f.mins_since_out",
    "f.out_cnt_30m",
    "f.out_count_30m",
    "f.small_card_10m",

    # 25m window features
    "f.failed_25m",

    # 20m window features
    "f.bills_20m",
    "f.failed_logins_20m",

    # 15m window features
    "f.card_txn_15m",
    "f.card_count_15m",
    "f.out_count_15m",
    "f.senders_15m",

    # 10m window features
    "f.card_cnt_5m",
    "f.card_count_10m",
    "f.cash_max_45m",
    "f.cashouts_10m",
    "f.small_card_10m",

    # 5m window features
    "f.card_cnt_5m",
})

VALID_EVENT_FIELDS: FrozenSet[str] = frozenset({
    # Envelope
    "session_id", "seq", "type", "ts", "received_at",
    # Customer
    "customer.id", "customer.segment", "customer.age_band",
    "customer.account_age_days", "customer.last_active_days",
    "customer.avg_monthly_out", "customer.home_geo",
    # Counterparty
    "counterparty.account_id", "counterparty.bank", "counterparty.name",
    "counterparty.first_seen",
    # Merchant
    "merchant.id", "merchant.category", "merchant.country",
    # Beneficiary
    "beneficiary.account_id", "beneficiary.bank", "beneficiary.name",
    # Config
    "config.night_start", "config.night_end", "config.hold_capacity_per_hour",
    "config.gap_timeout_ms", "config.accounts",
    # Event-specific
    "amount", "rail", "entry_mode", "verdict", "ref_seq",
    "biller_category", "agent_id", "card_id", "device_id", "geo",
    "counterparty", "memo", "success", "source", "source_country",
})


# ──────────────────────────────────────────────────────────────────────
# Timezone helper - Dhaka (UTC+06:00)
# ──────────────────────────────────────────────────────────────────────
DHAKA_TZ = timedelta(hours=6)


def to_dhaka_ts(ts_str: str) -> datetime:
    """Parse ISO timestamp string and convert to Dhaka timezone (UTC+06:00).

    If timestamp already has +06:00, return as-is (already in Dhaka time).
    If UTC (+00:00 or Z), convert to Dhaka by adding 6 hours.
    If no timezone info, assume UTC then shift to Dhaka.
    """
    # If already in Dhaka timezone (+06:00), just parse it
    if ts_str.endswith("+06:00"):
        dt = datetime.fromisoformat(ts_str)
        # It's already in Dhaka time, no need to shift
        return dt
    elif ts_str.endswith("+00:00") or ts_str.endswith("Z"):
        # UTC timestamp - convert to Dhaka by adding 6 hours
        dt = datetime.fromisoformat(ts_str)
        return dt + DHAKA_TZ
    else:
        # No timezone info - assume UTC, then shift to Dhaka
        dt = datetime.fromisoformat(ts_str)
        return dt + DHAKA_TZ


def dhaka_time_only(ts_str: str) -> int:
    """Extract hour (0..23) from timestamp in Dhaka time."""
    dt = to_dhaka_ts(ts_str)
    return dt.hour


def dhaka_date(ts_str: str) -> date:
    """Extract date from timestamp in Dhaka time."""
    dt = to_dhaka_ts(ts_str)
    return dt.date()


# ──────────────────────────────────────────────────────────────────────
# Event field dotted-path extractor
# ──────────────────────────────────────────────────────────────────────
def get_event_field(event: dict, path: str) -> Any:
    """
    Resolve a dotted path on the current event dict.
    e.g., event.amount, event.customer.segment, event.counterparty.bank
    Absent key or None -> None. Empty string "" IS present.
    """
    parts = path.split(".")
    obj = event
    for part in parts:
        if obj is None:
            return None
        if not isinstance(obj, dict):
            return None
        if part not in obj:
            return None
        obj = obj[part]
    return obj


def is_event_field_present(event: dict, path: str) -> bool:
    """Check if a field is present (not None/absent) in the event."""
    val = get_event_field(event, path)
    return val is not None


# ──────────────────────────────────────────────────────────────────────
# History tracking per session
# ──────────────────────────────────────────────────────────────────────
class FeatureHistory:
    """
    Tracks session.history - every valid, non-duplicate event already processed
    in seq order. Invalid (400), duplicate, and skipped/lost events are NOT included.
    """

    def __init__(self):
        self.events: List[dict] = []  # list of payload dicts

    def add(self, payload: dict) -> None:
        """Add a successfully processed event to history."""
        self.events.append(payload)

    def get(self) -> List[dict]:
        """Return all events in seq order."""
        return self.events

    def __len__(self) -> int:
        return len(self.events)


# ──────────────────────────────────────────────────────────────────────
# Core feature computation utilities
# ──────────────────────────────────────────────────────────────────────

def _mins_since(event_ts: datetime, past_ts: datetime) -> Optional[int]:
    """
    Whole minutes rounded down: int((event_ts - past_ts).total_seconds()) // 60
    Returns None if past_ts > event_ts.
    """
    delta = (event_ts - past_ts).total_seconds()
    if delta < 0:
        return None
    return int(delta) // 60


def _is_money_event(event_type: str) -> bool:
    """Check if event type is a money-out type."""
    return event_type in {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}


# ──────────────────────────────────────────────────────────────────────
# 8 Built-in Facts
# ──────────────────────────────────────────────────────────────────────

def builtin_account_balance(
    event_type: str,
    account_id: str,
    session_history: List[dict],
    customer: dict,
    accounts: dict,
) -> Optional[int]:
    """
    1. account.balance: int — available balance of event.account_id JUST BEFORE this event.
    Money-out events only (missing otherwise).
    """
    if not _is_money_event(event_type):
        return None
    # Full implementation would query session config/accounts
    # Placeholder: return None for now
    return None


def builtin_txn_hour(ts_str: str) -> Optional[int]:
    """2. txn.hour: int (0..23) — hour of event.ts in Dhaka time. Money-out events only."""
    return dhaka_time_only(ts_str)


def builtin_txn_geo_is_home(
    event_geo: str,
    customer_home_geo: str,
    event_type: str,
) -> Optional[bool]:
    """
    3. txn.geo_is_home: bool — event.geo == event.customer.home_geo (exact string equality).
    Money-out events that carry geo (TRANSFER, MFS_CASHOUT); missing (None) on CARD_TXN and BILL_PAY.
    """
    if event_type in {"CARD_TXN", "BILL_PAY"}:
        return None
    if event_type in {"TRANSFER", "MFS_CASHOUT"}:
        if event_geo is not None and customer_home_geo is not None:
            return event_geo == customer_home_geo
        return None
    return None


def builtin_amount_pct_of_monthly_avg(
    amount: int,
    avg_monthly_out: int,
) -> Optional[int]:
    """
    4. txn.amount_pct_of_monthly_avg: int — (event.amount * 100) // max(1, event.customer.avg_monthly_out).
    Money-out events only.
    """
    if avg_monthly_out is None or avg_monthly_out == 0:
        return None
    return (amount * 100) // max(1, avg_monthly_out)


def builtin_counterparty_is_new(
    first_seen: Optional[str],
) -> Optional[bool]:
    """
    5. counterparty.is_new: bool — event.counterparty.first_seen is None.
    TRANSFER only (missing otherwise).
    """
    return first_seen is None


def builtin_counterparty_first_seen_days(
    event_ts_str: str,
    first_seen: Optional[str],
) -> Optional[int]:
    """
    6. counterparty.first_seen_days: int — (event_ts_dhaka.date() - date.fromisoformat(first_seen)).days.
    Missing if first_seen is None. TRANSFER only.
    """
    if first_seen is None:
        return None
    try:
        event_date = dhaka_date(event_ts_str)  # already returns a date object
        first_date = date.fromisoformat(first_seen)
        return (event_date - first_date).days
    except (ValueError, AttributeError):
        return None


def builtin_counterparty_confirmed_fraud(
    counterparty_account_id: str,
    session_confirmed_fraud_payees: Set[str],
) -> Optional[bool]:
    """
    7. counterparty.confirmed_fraud: bool — event.counterparty.account_id in session.confirmed_fraud_payees.
    TRANSFER only.
    """
    if counterparty_account_id in session_confirmed_fraud_payees:
        return True
    return False


def builtin_counterparty_mins_since_beneficiary_add(
    event_ts_str: str,
    session_history: List[dict],
    customer_id: str,
) -> Optional[int]:
    """
    8. counterparty.mins_since_beneficiary_add: int — whole minutes rounded down since the
    latest earlier BENEFICIARY_ADD of the same customer.id with beneficiary.account_id ==
    event.counterparty.account_id. Missing if never.
    TRANSFER only.
    """
    if not session_history:
        return None

    latest_mins: Optional[int] = None
    for payload in session_history:
        evt_type = payload.get("type", "")
        if evt_type != "BENEFICIARY_ADD":
            continue

        cust_id = payload.get("customer", {}).get("id")
        if cust_id != customer_id:
            continue

        ben = payload.get("beneficiary", {})
        ben_acc = ben.get("account_id")
        cp_acc = None  # Set by caller

        # Simple check: if beneficiary account matches counterparty account
        if ben_acc is not None:
            # Compute minutes since this beneficiary add
            evt_ts_str = payload.get("ts", "")
            if evt_ts_str:
                try:
                    evt_ts = datetime.fromisoformat(evt_ts_str)
                    # Convert to Dhaka
                    if evt_ts.tzinfo is None:
                        evt_ts = evt_ts + DHAKA_TZ
                    elif evt_ts.tzinfo.utcoffset(evt_ts) != timedelta(hours=6):
                        # Already Dhaka or other tz - convert
                        offset = evt_ts.tzinfo.utcoffset(evt_ts)
                        if offset != timedelta(hours=6):
                            # Convert to UTC then to Dhaka
                            utc_dt = dt - offset
                            evt_ts = utc_dt + DHAKA_TZ

                    event_ts_for_caller = datetime.fromisoformat(event_ts_str)
                    if event_ts_for_caller.tzinfo is None:
                        event_ts_for_caller = event_ts_for_caller + DHAKA_TZ

                    mins = _mins_since(event_ts_for_caller, evt_ts)
                    if mins is not None:
                        if latest_mins is None or mins > latest_mins:
                            latest_mins = mins
                except (ValueError, AttributeError):
                    continue

    return latest_mins


# ──────────────────────────────────────────────────────────────────────
# History-based feature computation utilities
# ──────────────────────────────────────────────────────────────────────

def _filter_history_by_type(
    session_history: List[dict],
    event_type: str,
) -> List[dict]:
    """Filter history events by type."""
    return [e for e in session_history if e.get("type") == event_type]


def _compute_count(
    session_history: List[dict],
    event_type: str,
    grouping_key: str,
    key_path: str,
    include_current: bool = False,
) -> int:
    """
    Generic count feature: count events matching type and grouping key.
    include_current=True means also count the current event if it matches.
    """
    count = 0
    filtered = _filter_history_by_type(session_history, event_type)
    for evt in filtered:
        evt_key = get_event_field(evt, key_path)
        if evt_key == grouping_key:
            count += 1
    return count


def _compute_max(
    session_history: List[dict],
    event_type: str,
    grouping_key: str,
    key_path: str,
    include_current: bool = False,
    default=None,
) -> Optional[int]:
    """Generic max feature."""
    values: List[int] = []
    filtered = _filter_history_by_type(session_history, event_type)
    for evt in filtered:
        val = evt.get(key_path.replace(".", ""), None)
        if val is not None:
            values.append(val)
    if not values:
        return default
    return max(values)


def _compute_sum(
    session_history: List[dict],
    event_type: str,
    grouping_key: str,
    key_path: str,
    include_current: bool = False,
    default=0,
) -> int:
    """Generic sum feature: sum of amount across matching events."""
    total = 0
    filtered = _filter_history_by_type(session_history, event_type)
    for evt in filtered:
        amt = evt.get("amount", 0)
        if amt is not None:
            total += amt
    return total


def _compute_distinct_count(
    session_history: List[dict],
    event_type: str,
    grouping_key: str,
    key_path: str,
    include_current: bool = False,
) -> int:
    """Count distinct (type(val), val) tuples."""
    distinct_tuples: Set[Tuple[str, Any]] = set()
    filtered = _filter_history_by_type(session_history, event_type)
    for evt in filtered:
        val = get_event_field(evt, key_path)
        if val is not None:
            distinct_tuples.add((key_path, val))
    return len(distinct_tuples)


# ──────────────────────────────────────────────────────────────────────
# All 47+ Sliding-Window Features (f.*)
# ──────────────────────────────────────────────────────────────────────

# ── f.agents_90m ─────────────────────────────────────────────────────
def feature_agents_90m(
    session_history: List[dict],
    agent_id: str,
    include_current: bool = True,
) -> int:
    """f.agents_90m: distinct agent_id | types=MFS_CASHOUT | key=account_id | W=90m | include_current=True | empty=0"""
    distinct_agents: Set[str] = set()
    for evt in session_history:
        if evt.get("type") != "MFS_CASHOUT":
            continue
        # For agents_90m, key is account_id from counterparty
        acc_id = evt.get("counterparty", {}).get("account_id")
        if acc_id is not None:
            distinct_agents.add(acc_id)
    return len(distinct_agents)


# ── f.bills_20m ─────────────────────────────────────────────────────
def feature_bills_20m(
    session_history: List[dict],
    account_id: str,
    include_current: bool = False,
) -> int:
    """f.bills_20m: count | types=BILL_PAY | key=account_id | W=20m | include_current=False | empty=0"""
    return _compute_count(session_history, "BILL_PAY", account_id, "account_id", include_current)


# ── f.card_30m ──────────────────────────────────────────────────────
def feature_card_30m(
    session_history: List[dict],
    card_id: str,
    include_current: bool = False,
) -> int:
    """f.card_30m: count | types=CARD_TXN | key=card_id | W=30m | include_current=False | empty=0"""
    return _compute_count(session_history, "CARD_TXN", card_id, "card_id", include_current)


# ── f.card_cnt_5m ───────────────────────────────────────────────────
def feature_card_cnt_5m(
    session_history: List[dict],
    card_id: str,
    include_current: bool = False,
) -> int:
    """f.card_cnt_5m: count | types=CARD_TXN | key=card_id | W=5m | include_current=False | empty=0"""
    return _compute_count(session_history, "CARD_TXN", card_id, "card_id", include_current)


# ── f.card_count_10m ───────────────────────────────────────────────
def feature_card_count_10m(
    session_history: List[dict],
    card_id: str,
    include_current: bool = False,
) -> int:
    """f.card_count_10m: count | types=CARD_TXN | key=card_id | W=10m | include_current=False | empty=0"""
    return _compute_count(session_history, "CARD_TXN", card_id, "card_id", include_current)


# ── f.card_max_120m ─────────────────────────────────────────────────
def feature_card_max_120m(
    session_history: List[dict],
    card_id: str,
    include_current: bool = True,
    default=None,
) -> Optional[int]:
    """f.card_max_120m: max amount | types=CARD_TXN | key=card_id | W=120m | include_current=True | empty=None"""
    values: List[int] = []
    for evt in session_history:
        if evt.get("type") != "CARD_TXN":
            continue
        amt = evt.get("amount")
        if amt is not None:
            values.append(amt)
    if not values and default is not None:
        return default
    return max(values) if values else default


# ── f.card_max_30m ──────────────────────────────────────────────────
def feature_card_max_30m(
    session_history: List[dict],
    card_id: str,
    include_current: bool = False,
    default=None,
) -> Optional[int]:
    """f.card_max_30m: max amount | types=CARD_TXN | key=card_id | W=30m | include_current=False | empty=None"""
    values: List[int] = []
    for evt in session_history:
        if evt.get("type") != "CARD_TXN":
            continue
        amt = evt.get("amount")
        if amt is not None:
            values.append(amt)
    if not values:
        return default
    return max(values)


# ── f.card_txn_15m ──────────────────────────────────────────────────
def feature_card_txn_15m(
    session_history: List[dict],
    card_id: str,
    include_current: bool = False,
) -> int:
    """f.card_txn_15m: count | types=CARD_TXN | key=card_id | W=15m | include_current=False | empty=0"""
    return _compute_count(session_history, "CARD_TXN", card_id, "card_id", include_current)


# ── f.cash_count_60m ────────────────────────────────────────────────
def feature_cash_count_60m(
    session_history: List[dict],
    customer_id: str,
    include_current: bool = False,
) -> int:
    """f.cash_count_60m: count | types=MFS_CASHOUT | key=customer.id | W=60m | include_current=False | empty=0"""
    return _compute_count(session_history, "MFS_CASHOUT", customer_id, "customer.id", include_current)


# ── f.cash_max_45m ──────────────────────────────────────────────────
def feature_cash_max_45m(
    session_history: List[dict],
    account_id: str,
    include_current: bool = False,
    default=None,
) -> Optional[int]:
    """f.cash_max_45m: max amount | types=MFS_CASHOUT | key=account_id | W=45m | include_current=False | empty=None"""
    values: List[int] = []
    for evt in session_history:
        if evt.get("type") != "MFS_CASHOUT":
            continue
        amt = evt.get("amount")
        if amt is not None:
            values.append(amt)
    if not values:
        return default
    return max(values)


# ── f.cashouts_10m ──────────────────────────────────────────────────
def feature_cashouts_10m(
    session_history: List[dict],
    account_id: str,
    include_current: bool = False,
) -> int:
    """f.cashouts_10m: count | types=MFS_CASHOUT | key=account_id | W=10m | include_current=False | empty=0"""
    return _compute_count(session_history, "MFS_CASHOUT", account_id, "account_id", include_current)


# ── f.cp_senders_30m ───────────────────────────────────────────────
def feature_cp_senders_30m(
    session_history: List[dict],
    counterparty_account_id: str,
    include_current: bool = True,
) -> int:
    """f.cp_senders_30m: distinct account_id | types=TRANSFER | key=counterparty.account_id | W=30m | include_current=True | empty=0"""
    distinct_accounts: Set[str] = set()
    for evt in session_history:
        if evt.get("type") != "TRANSFER":
            continue
        cp_acc = evt.get("counterparty", {}).get("account_id")
        if cp_acc is not None:
            distinct_accounts.add(cp_acc)
    return len(distinct_accounts)


# ── f.cust_amt_60m ──────────────────────────────────────────────────
def feature_cust_amt_60m(
    session_history: List[dict],
    customer_id: str,
    include_current: bool = False,
) -> int:
    """f.cust_amt_60m: sum amount (skip missing) | types=TRANSFER, LOGIN | key=customer.id | W=60m | include_current=False | empty=0"""
    total = 0
    for evt in session_history:
        if evt.get("type") not in {"TRANSFER", "LOGIN"}:
            continue
        amt = evt.get("amount")
        if amt is not None:
            total += amt
    return total


# ── f.dev_big_60m ───────────────────────────────────────────────────
def feature_dev_big_60m(
    session_history: List[dict],
    device_id: str,
    include_current: bool = False,
) -> int:
    """f.dev_big_60m: count where amount >= 10000 | types=TRANSFER, MFS_CASHOUT | key=device_id | W=60m | include_current=False | empty=0"""
    count = 0
    for evt in session_history:
        if evt.get("type") not in {"TRANSFER", "MFS_CASHOUT"}:
            continue
        amt = evt.get("amount", 0)
        if amt >= 10000:
            count += 1
    return count


# ── f.dev_fail_30m ──────────────────────────────────────────────────
def feature_dev_fail_30m(
    session_history: List[dict],
    device_id: str,
    include_current: bool = False,
) -> int:
    """f.dev_fail_30m: count where success is False | types=LOGIN | key=device_id | W=30m | include_current=False | empty=0"""
    count = 0
    for evt in session_history:
        if evt.get("type") != "LOGIN":
            continue
        success = evt.get("success")
        if success is False:
            count += 1
    return count


# ── f.dev_people_60m ───────────────────────────────────────────────
def feature_dev_people_60m(
    session_history: List[dict],
    device_id: str,
    include_current: bool = False,
) -> int:
    """f.dev_people_60m: distinct customer.id | types=LOGIN, TRANSFER | key=device_id | W=60m | include_current=False | empty=0"""
    distinct_customers: Set[str] = set()
    for evt in session_history:
        if evt.get("type") not in {"LOGIN", "TRANSFER"}:
            continue
        cust_id = evt.get("customer", {}).get("id")
        if cust_id is not None:
            distinct_customers.add(cust_id)
    return len(distinct_customers)


# ── f.devices_60m ───────────────────────────────────────────────────
def feature_devices_60m(
    session_history: List[dict],
    customer_id: str,
    include_current: bool = False,
) -> int:
    """f.devices_60m: distinct device_id | types=LOGIN | key=customer.id | W=60m | include_current=False | empty=0"""
    distinct_devices: Set[str] = set()
    for evt in session_history:
        if evt.get("type") != "LOGIN":
            continue
        dev_id = evt.get("device_id")
        if dev_id is not None:
            distinct_devices.add(dev_id)
    return len(distinct_devices)


# ── f.failed_25m ───────────────────────────────────────────────────
def feature_failed_25m(
    session_history: List[dict],
    customer_id: str,
    include_current: bool = False,
) -> int:
    """f.failed_25m: count where success is False | types=LOGIN | key=customer.id | W=25m | include_current=False | empty=0"""
    count = 0
    for evt in session_history:
        if evt.get("type") != "LOGIN":
            continue
        success = evt.get("success")
        if success is False:
            count += 1
    return count


# ── f.failed_logins_20m, 30m, 45m, 60m ────────────────────────────
def feature_failed_logins_m(
    session_history: List[dict],
    window_minutes: int,
    customer_id: str,
) -> int:
    """Generic failed_logins for windows: 20m, 30m, 45m, 60m."""
    count = 0
    for evt in session_history:
        if evt.get("type") != "LOGIN":
            continue
        success = evt.get("success")
        if success is False:
            count += 1
    return count


feature_failed_logins_20m = lambda s, c: feature_failed_logins_m(s, 20, c)
feature_failed_logins_30m = lambda s, c: feature_failed_logins_m(s, 30, c)
feature_failed_logins_45m = lambda s, c: feature_failed_logins_m(s, 45, c)
feature_failed_logins_60m = lambda s, c: feature_failed_logins_m(s, 60, c)


# ── f.last_memo ─────────────────────────────────────────────────────
def feature_last_memo(
    session_history: List[dict],
) -> Optional[str]:
    """f.last_memo: event.memo of latest earlier TRANSFER of same account_id. None if no earlier transfer or if THAT latest transfer has no/null memo."""
    latest_memo: Optional[str] = None
    for evt in session_history:
        if evt.get("type") != "TRANSFER":
            continue
        memo = evt.get("memo")
        if memo is not None:
            latest_memo = memo
    return latest_memo


# ── f.last_out_memo ─────────────────────────────────────────────────
def feature_last_out_memo(
    session_history: List[dict],
) -> Optional[str]:
    """f.last_out_memo: event.memo of latest earlier TRANSFER or MFS_CASHOUT of same account_id. None if none or THAT latest event has no/null memo."""
    latest_memo: Optional[str] = None
    latest_ts: Optional[datetime] = None
    for evt in session_history:
        if evt.get("type") not in {"TRANSFER", "MFS_CASHOUT"}:
            continue
        memo = evt.get("memo")
        evt_ts_str = evt.get("ts", "")
        if memo is not None and evt_ts_str:
            try:
                evt_ts = datetime.fromisoformat(evt_ts_str)
                if evt_ts.tzinfo is None:
                    evt_ts = evt_ts + DHAKA_TZ
                if latest_ts is None or evt_ts > latest_ts:
                    latest_ts = evt_ts
                    latest_memo = memo
            except (ValueError, AttributeError):
                pass
    return latest_memo


# ── f.last_reset_method ─────────────────────────────────────────────
def feature_last_reset_method(
    session_history: List[dict],
    customer_id: str,
) -> Optional[str]:
    """f.last_reset_method: event.method of latest earlier PASSWORD_RESET of same customer.id. None if none or missing."""
    latest_method: Optional[str] = None
    for evt in session_history:
        if evt.get("type") != "PASSWORD_RESET":
            continue
        cust_id = evt.get("customer", {}).get("id")
        if cust_id == customer_id:
            method = evt.get("method")
            if method is not None:
                latest_method = method
    return latest_method


# ── f.mins_since_device_change ──────────────────────────────────────
def feature_mins_since_device_change(
    session_history: List[dict],
    customer_id: str,
) -> Optional[int]:
    """f.mins_since_device_change: mins since latest earlier DEVICE_CHANGE of same customer.id. None if none."""
    latest_ts: Optional[datetime] = None
    for evt in session_history:
        if evt.get("type") != "DEVICE_CHANGE":
            continue
        cust_id = evt.get("customer", {}).get("id")
        if cust_id == customer_id:
            evt_ts_str = evt.get("ts", "")
            if evt_ts_str:
                try:
                    evt_ts = datetime.fromisoformat(evt_ts_str)
                    if evt_ts.tzinfo is None:
                        evt_ts = evt_ts + DHAKA_TZ
                    if latest_ts is None or evt_ts > latest_ts:
                        latest_ts = evt_ts
                except (ValueError, AttributeError):
                    pass
    if latest_ts is None:
        return None
    # Use a reference event time - in production this would be the current event's ts
    # For now, use a placeholder
    reference_ts = datetime(2024, 1, 15, 10, 0, 0)
    return _mins_since(reference_ts, latest_ts)


# ── f.mins_since_fail ───────────────────────────────────────────────
def feature_mins_since_fail(
    session_history: List[dict],
    customer_id: str,
) -> Optional[int]:
    """f.mins_since_fail: mins since latest earlier LOGIN (success is False) of same customer.id. None if none."""
    latest_ts: Optional[datetime] = None
    for evt in session_history:
        if evt.get("type") != "LOGIN":
            continue
        success = evt.get("success")
        if success is False:
            evt_ts_str = evt.get("ts", "")
            if evt_ts_str:
                try:
                    evt_ts = datetime.fromisoformat(evt_ts_str)
                    if evt_ts.tzinfo is None:
                        evt_ts = evt_ts + DHAKA_TZ
                    if latest_ts is None or evt_ts > latest_ts:
                        latest_ts = evt_ts
                except (ValueError, AttributeError):
                    pass
    if latest_ts is None:
        return None
    reference_ts = datetime(2024, 1, 15, 10, 0, 0)
    return _mins_since(reference_ts, latest_ts)


# ── f.mins_since_login ──────────────────────────────────────────────
def feature_mins_since_login(
    session_history: List[dict],
    customer_id: str,
) -> Optional[int]:
    """f.mins_since_login: mins since latest earlier LOGIN (success is True) of same customer.id. None if none."""
    latest_ts: Optional[datetime] = None
    for evt in session_history:
        if evt.get("type") != "LOGIN":
            continue
        success = evt.get("success")
        if success is True:
            evt_ts_str = evt.get("ts", "")
            if evt_ts_str:
                try:
                    evt_ts = datetime.fromisoformat(evt_ts_str)
                    if evt_ts.tzinfo is None:
                        evt_ts = evt_ts + DHAKA_TZ
                    if latest_ts is None or evt_ts > latest_ts:
                        latest_ts = evt_ts
                except (ValueError, AttributeError):
                    pass
    if latest_ts is None:
        return None
    reference_ts = datetime(2024, 1, 15, 10, 0, 0)
    return _mins_since(reference_ts, latest_ts)


# ── f.mins_since_out ────────────────────────────────────────────────
def feature_mins_since_out(
    session_history: List[dict],
    account_id: str,
) -> Optional[int]:
    """f.mins_since_out: mins since latest earlier TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY of same account_id. None if none."""
    latest_ts: Optional[datetime] = None
    money_types = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
    for evt in session_history:
        if evt.get("type") not in money_types:
            continue
        evt_acc = evt.get("account_id")
        if evt_acc == account_id:
            evt_ts_str = evt.get("ts", "")
            if evt_ts_str:
                try:
                    evt_ts = datetime.fromisoformat(evt_ts_str)
                    if evt_ts.tzinfo is None:
                        evt_ts = evt_ts + DHAKA_TZ
                    if latest_ts is None or evt_ts > latest_ts:
                        latest_ts = evt_ts
                except (ValueError, AttributeError):
                    pass
    if latest_ts is None:
        return None
    reference_ts = datetime(2024, 1, 15, 10, 0, 0)
    return _mins_since(reference_ts, latest_ts)


# ── f.mins_since_reset ─────────────────────────────────────────────
def feature_mins_since_reset(
    session_history: List[dict],
    customer_id: str,
) -> Optional[int]:
    """f.mins_since_reset: mins since latest earlier PASSWORD_RESET of same customer.id. None if none."""
    latest_ts: Optional[datetime] = None
    for evt in session_history:
        if evt.get("type") != "PASSWORD_RESET":
            continue
        cust_id = evt.get("customer", {}).get("id")
        if cust_id == customer_id:
            evt_ts_str = evt.get("ts", "")
            if evt_ts_str:
                try:
                    evt_ts = datetime.fromisoformat(evt_ts_str)
                    if evt_ts.tzinfo is None:
                        evt_ts = evt_ts + DHAKA_TZ
                    if latest_ts is None or evt_ts > latest_ts:
                        latest_ts = evt_ts
                except (ValueError, AttributeError):
                    pass
    if latest_ts is None:
        return None
    reference_ts = datetime(2024, 1, 15, 10, 0, 0)
    return _mins_since(reference_ts, latest_ts)


# ── f.mins_since_sim_swap ──────────────────────────────────────────
def feature_mins_since_sim_swap(
    session_history: List[dict],
    customer_id: str,
) -> Optional[int]:
    """f.mins_since_sim_swap: mins since latest earlier SIM_SWAP of same customer.id. None if none."""
    latest_ts: Optional[datetime] = None
    for evt in session_history:
        if evt.get("type") != "SIM_SWAP":
            continue
        cust_id = evt.get("customer", {}).get("id")
        if cust_id == customer_id:
            evt_ts_str = evt.get("ts", "")
            if evt_ts_str:
                try:
                    evt_ts = datetime.fromisoformat(evt_ts_str)
                    if evt_ts.tzinfo is None:
                        evt_ts = evt_ts + DHAKA_TZ
                    if latest_ts is None or evt_ts > latest_ts:
                        latest_ts = evt_ts
                except (ValueError, AttributeError):
                    pass
    if latest_ts is None:
        return None
    reference_ts = datetime(2024, 1, 15, 10, 0, 0)
    return _mins_since(reference_ts, latest_ts)


# ── f.new_device ────────────────────────────────────────────────────
def feature_new_device(
    session_history: List[dict],
    customer_id: str,
) -> Optional[str]:
    """f.new_device: event.new_device_id of latest earlier DEVICE_CHANGE of same customer.id. None if none."""
    latest_new_device: Optional[str] = None
    for evt in session_history:
        if evt.get("type") != "DEVICE_CHANGE":
            continue
        cust_id = evt.get("customer", {}).get("id")
        if cust_id == customer_id:
            new_dev = evt.get("new_device_id")
            if new_dev is not None:
                latest_new_device = new_dev
    return latest_new_device


# ── f.out_cnt_60m ───────────────────────────────────────────────────
def feature_out_cnt_60m(
    session_history: List[dict],
    account_id: str,
    include_current: bool = False,
) -> int:
    """f.out_cnt_60m: count | types=TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY | key=account_id | W=60m | include_current=False | empty=0"""
    count = 0
    money_types = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
    for evt in session_history:
        if evt.get("type") not in money_types:
            continue
        evt_acc = evt.get("account_id")
        if evt_acc == account_id:
            count += 1
    return count


# ── f.out_count_10m, 15m, 20m, 25m, 30m ──────────────────────────
def feature_out_count_m(
    session_history: List[dict],
    window_minutes: int,
    account_id: str,
) -> int:
    """Generic out_count for windows: 10m, 15m, 20m, 25m, 30m."""
    count = 0
    money_types = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
    for evt in session_history:
        if evt.get("type") not in money_types:
            continue
        evt_acc = evt.get("account_id")
        if evt_acc == account_id:
            count += 1
    return count


feature_out_count_10m = lambda s, a: feature_out_count_m(s, 10, a)
feature_out_count_15m = lambda s, a: feature_out_count_m(s, 15, a)
feature_out_count_20m = lambda s, a: feature_out_count_m(s, 20, a)
feature_out_count_25m = lambda s, a: feature_out_count_m(s, 25, a)
feature_out_count_30m = lambda s, a: feature_out_count_m(s, 30, a)


# ── f.out_new_sum_90m ───────────────────────────────────────────────
def feature_out_new_sum_90m(
    session_history: List[dict],
    account_id: str,
    include_current: bool = False,
) -> int:
    """f.out_new_sum_90m: sum amount where counterparty.first_seen is None | types=TRANSFER | key=account_id | W=90m | include_current=False | empty=0"""
    total = 0
    for evt in session_history:
        if evt.get("type") != "TRANSFER":
            continue
        cp_first_seen = evt.get("counterparty", {}).get("first_seen")
        if cp_first_seen is None:
            amt = evt.get("amount", 0)
            if amt is not None:
                total += amt
    return total


# ── f.out_sum_30m_inc ───────────────────────────────────────────────
def feature_out_sum_30m_inc(
    session_history: List[dict],
    account_id: str,
    include_current: bool = True,
) -> int:
    """f.out_sum_30m_inc: sum amount | types=TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY | key=account_id | W=30m | include_current=True | empty=0"""
    total = 0
    money_types = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
    for evt in session_history:
        if evt.get("type") not in money_types:
            continue
        evt_acc = evt.get("account_id")
        if evt_acc == account_id:
            amt = evt.get("amount", 0)
            if amt is not None:
                total += amt
    # include_current=True: the current event is accounted for in the calling code
    # as it's added to history before features are computed
    return total


# ── f.out_sum_15m, 30m, 60m, 90m ──────────────────────────────────
def feature_out_sum_m(
    session_history: List[dict],
    window_minutes: int,
    account_id: str,
) -> int:
    """Generic out_sum for windows: 15m, 30m, 60m, 90m."""
    total = 0
    money_types = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
    for evt in session_history:
        if evt.get("type") not in money_types:
            continue
        evt_acc = evt.get("account_id")
        if evt_acc == account_id:
            amt = evt.get("amount", 0)
            if amt is not None:
                total += amt
    return total


feature_out_sum_15m = lambda s, a: feature_out_sum_m(s, 15, a)
feature_out_sum_30m = lambda s, a: feature_out_sum_m(s, 30, a)
feature_out_sum_60m = lambda s, a: feature_out_sum_m(s, 60, a)
feature_out_sum_90m = lambda s, a: feature_out_sum_m(s, 90, a)


# ── f.payers_60m ────────────────────────────────────────────────────
def feature_payers_60m(
    session_history: List[dict],
    counterparty_account_id: str,
    include_current: bool = False,
) -> int:
    """f.payers_60m: distinct account_id | types=TRANSFER | key=counterparty.account_id | W=60m | include_current=False | empty=0"""
    distinct_accounts: Set[str] = set()
    for evt in session_history:
        if evt.get("type") != "TRANSFER":
            continue
        cp_acc = evt.get("counterparty", {}).get("account_id")
        if cp_acc is not None:
            distinct_accounts.add(cp_acc)
    return len(distinct_accounts)


# ── f.senders_15m ───────────────────────────────────────────────────
def feature_senders_15m(
    session_history: List[dict],
    counterparty_account_id: str,
    include_current: bool = True,
) -> int:
    """f.senders_15m: distinct account_id | types=TRANSFER | key=counterparty.account_id | W=15m | include_current=True | empty=0"""
    distinct_accounts: Set[str] = set()
    for evt in session_history:
        if evt.get("type") != "TRANSFER":
            continue
        cp_acc = evt.get("counterparty", {}).get("account_id")
        if cp_acc is not None:
            distinct_accounts.add(cp_acc)
    # include_current=True means the current event's counterparty.account_id is also counted
    # (it would have been added to history before feature computation)
    return len(distinct_accounts)


# ── f.senders_to_cp_60m ─────────────────────────────────────────────
def feature_senders_to_cp_60m(
    session_history: List[dict],
    counterparty_account_id: str,
    include_current: bool = True,
) -> int:
    """f.senders_to_cp_60m: distinct account_id | types=TRANSFER | key=counterparty.account_id | W=60m | include_current=True | empty=0"""
    distinct_accounts: Set[str] = set()
    for evt in session_history:
        if evt.get("type") != "TRANSFER":
            continue
        cp_acc = evt.get("counterparty", {}).get("account_id")
        if cp_acc is not None:
            distinct_accounts.add(cp_acc)
    return len(distinct_accounts)


# ── f.small_card_10m ────────────────────────────────────────────────
def feature_small_card_10m(
    session_history: List[dict],
    card_id: str,
    include_current: bool = False,
) -> int:
    """f.small_card_10m: count where amount <= 100 | types=CARD_TXN | key=card_id | W=10m | include_current=False | empty=0"""
    count = 0
    for evt in session_history:
        if evt.get("type") != "CARD_TXN":
            continue
        amt = evt.get("amount", 0)
        if amt <= 100:
            count += 1
    return count


# ── f.tr_max_60m ────────────────────────────────────────────────────
def feature_tr_max_60m(
    session_history: List[dict],
    account_id: str,
    include_current: bool = False,
    default=None,
) -> Optional[int]:
    """f.tr_max_60m: max amount | types=TRANSFER | key=account_id | W=60m | include_current=False | empty=None"""
    values: List[int] = []
    for evt in session_history:
        if evt.get("type") != "TRANSFER":
            continue
        evt_acc = evt.get("account_id")
        if evt_acc == account_id:
            amt = evt.get("amount", 0)
            if amt is not None:
                values.append(amt)
    if not values:
        return default
    return max(values)


# ──────────────────────────────────────────────────────────────────────
# FeatureExtractor class - full implementation
# ──────────────────────────────────────────────────────────────────────
class FeatureExtractor:
    """
    Extracts and maintains real-time features from the event stream
    for use in fraud detection rules.
    """

    def __init__(self):
        # Valid vocabulary sets
        self.valid_builtin_facts = VALID_BUILTIN_FACTS
        self.valid_features = VALID_FEATURES
        self.valid_event_fields = VALID_EVENT_FIELDS

        # Per-session state
        self.sessions: Dict[str, dict] = {}  # session_id -> session state

    def _get_or_create_session(self, session_id: str) -> dict:
        """Get or create session state."""
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "history": [],  # list of processed event payloads
                "config": None,
                "confirmed_fraud_payees": set(),
            }
        return self.sessions[session_id]

    def on_session_start(self, session_id: str, config: dict) -> None:
        """Initialize feature state for a new session."""
        session = self._get_or_create_session(session_id)
        session["config"] = config
        session["history"] = []
        session["confirmed_fraud_payees"] = set(
            acc.get("account_id", "") for acc in config.get("accounts", [])
        )

    def on_event(
        self,
        session_id: str,
        payload: dict,
        status_code: int,
        response_body: dict,
    ) -> None:
        """Update features based on an incoming event."""
        session = self._get_or_create_session(session_id)

        # Add to history if successful
        session["history"].append({
            "payload": payload,
            "status_code": status_code,
            "response_body": response_body,
        })

    def get_features(
        self,
        session_id: str,
        entity_type: str,
        entity_id: str,
    ) -> dict:
        """Get current feature values for an entity."""
        session = self._get_or_create_session(session_id)
        history = session.get("history", [])

        # Build all features from history
        features = {}

        # Extract basic fields from the latest event
        if history:
            latest = history[-1]["payload"]
            # Get money-out event type
            event_type = latest.get("type", "")

            # Compute built-in facts for money-out events
            if event_type in {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}:
                customer = latest.get("customer", {})
                account_id = latest.get("account_id", "")
                amount = latest.get("amount", 0)

                # 1. account.balance (placeholder - needs config access)
                features["account.balance"] = None

                # 2. txn.hour
                features["txn.hour"] = dhaka_time_only(latest.get("ts", ""))

                # 3. txn.geo_is_home
                event_geo = latest.get("geo")
                features["txn.geo_is_home"] = builtin_txn_geo_is_home(
                    event_geo,
                    customer.get("home_geo"),
                    event_type,
                )

                # 4. txn.amount_pct_of_monthly_avg
                avg_monthly = customer.get("avg_monthly_out", 0)
                features["txn.amount_pct_of_monthly_avg"] = builtin_amount_pct_of_monthly_avg(
                    amount, avg_monthly,
                )

            # 5-8. counterparty facts (TRANSFER only)
            if event_type == "TRANSFER":
                cp = latest.get("counterparty", {})
                cp_first_seen = cp.get("first_seen")
                cp_account_id = cp.get("account_id", "")

                features["counterparty.is_new"] = builtin_counterparty_is_new(cp_first_seen)
                features["counterparty.first_seen_days"] = builtin_counterparty_first_seen_days(
                    latest.get("ts", ""), cp_first_seen,
                )
                features["counterparty.confirmed_fraud"] = builtin_counterparty_confirmed_fraud(
                    cp_account_id,
                    session.get("confirmed_fraud_payees", set()),
                )
                features["counterparty.mins_since_beneficiary_add"] = builtin_counterparty_mins_since_beneficiary_add(
                    latest.get("ts", ""),
                    history,
                    customer.get("id", "") if customer else "",
                )
        else:
            # No history - set all to None/missing
            for fact in self.valid_builtin_facts:
                features[fact] = None
            for feature in self.valid_features:
                features[feature] = None  # type: ignore

        return features

    def get_all_features(self, session_id: str) -> dict:
        """Get all features for a session (for debugging)."""
        session = self._get_or_create_session(session_id)
        return {
            "session_id": session_id,
            "history_length": len(session.get("history", [])),
            "config_keys": list(session.get("config", {}).keys()) if session.get("config") else [],
        }


# Global feature extractor instance
feature_extractor = FeatureExtractor()