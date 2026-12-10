"""
Feature extraction module for Night Watch Rule Language.

Implements:
- Event field dotted-path extractor (event.<path>)
- 8 built-in facts
- All 49 sliding-window / history features (f.*)
- Exact closed vocabularies matching Night Watch Rule Language §2
- Dhaka timezone (UTC+06:00) windowing & calendar dates
- Whole-minute floor rounding: int((t - past_t).total_seconds()) // 60
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, date, timezone
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple


# ──────────────────────────────────────────────────────────────────────
# Closed vocabularies - MUST match Night Watch Rule Language §2 exactly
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
    "f.agents_90m",
    "f.bills_20m",
    "f.card_30m",
    "f.card_cnt_5m",
    "f.card_count_10m",
    "f.card_max_120m",
    "f.card_max_30m",
    "f.card_txn_15m",
    "f.cash_count_60m",
    "f.cash_max_45m",
    "f.cashouts_10m",
    "f.cp_senders_30m",
    "f.cust_amt_60m",
    "f.dev_big_60m",
    "f.dev_fail_30m",
    "f.dev_people_60m",
    "f.devices_60m",
    "f.failed_25m",
    "f.failed_logins_20m",
    "f.failed_logins_30m",
    "f.failed_logins_45m",
    "f.failed_logins_60m",
    "f.last_memo",
    "f.last_out_memo",
    "f.last_reset_method",
    "f.mins_since_device_change",
    "f.mins_since_fail",
    "f.mins_since_login",
    "f.mins_since_out",
    "f.mins_since_reset",
    "f.mins_since_sim_swap",
    "f.new_device",
    "f.out_cnt_60m",
    "f.out_count_10m",
    "f.out_count_15m",
    "f.out_count_20m",
    "f.out_count_25m",
    "f.out_count_30m",
    "f.out_new_sum_90m",
    "f.out_sum_30m_inc",
    "f.out_sum_15m",
    "f.out_sum_30m",
    "f.out_sum_60m",
    "f.out_sum_90m",
    "f.payers_60m",
    "f.senders_15m",
    "f.senders_to_cp_60m",
    "f.small_card_10m",
    "f.tr_max_60m",
})

VALID_EVENT_FIELDS: FrozenSet[str] = frozenset({
    "type",
    "amount",
    "account_id",
    "customer.id",
    "customer.segment",
    "customer.age_band",
    "customer.account_age_days",
    "customer.last_active_days",
    "customer.avg_monthly_out",
    "customer.home_geo",
    "geo",
    "device_id",
    "rail",
    "memo",
    "counterparty.account_id",
    "counterparty.bank",
    "counterparty.name",
    "counterparty.first_seen",
    "agent_id",
    "card_id",
    "merchant.id",
    "merchant.category",
    "merchant.country",
    "entry_mode",
    "biller_category",
    "source",
    "source_country",
    "success",
    "old_device_id",
    "new_device_id",
    "method",
    "beneficiary.account_id",
    "beneficiary.bank",
    "beneficiary.name",
    "ref_seq",
    "verdict",
    # Envelope fields (accessible via get_event_field)
    "session_id",
    "seq",
    "ts",
    "received_at",
})

MONEY_OUT_TYPES: FrozenSet[str] = frozenset({
    "TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"
})

# ──────────────────────────────────────────────────────────────────────
# Timezone helper - Dhaka (UTC+06:00)
# ──────────────────────────────────────────────────────────────────────
DHAKA_TZ = timedelta(hours=6)
DHAKA_ZONE = timezone(DHAKA_TZ)


def to_dhaka_ts(ts_str: str) -> datetime:
    """Parse ISO timestamp string and return timezone-aware datetime in Dhaka (UTC+06:00)."""
    if ts_str.endswith("Z"):
        dt = datetime.fromisoformat(ts_str[:-1] + "+00:00")
    else:
        dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(DHAKA_ZONE)


def dhaka_time_only(ts_str: str) -> int:
    """Extract hour (0..23) from timestamp in Dhaka time."""
    return to_dhaka_ts(ts_str).hour


def dhaka_date(ts_str: str) -> date:
    """Extract calendar date from timestamp in Dhaka time."""
    return to_dhaka_ts(ts_str).date()


# ──────────────────────────────────────────────────────────────────────
# Event field dotted-path extractor
# ──────────────────────────────────────────────────────────────────────
def get_event_field(event: dict, path: str) -> Any:
    """
    Resolve a dotted path on an event dict.
    Absent key or None -> None. Empty string "" IS present.
    """
    if not isinstance(event, dict) or not path:
        return None
    obj: Any = event
    for part in path.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def is_event_field_present(event: dict, path: str) -> bool:
    """Check if a field is present (not None/absent) in the event."""
    return get_event_field(event, path) is not None


def _strict_same_key(a: Any, b: Any) -> bool:
    """Compare two key values strictly (none never matches, bool != int)."""
    if a is None or b is None:
        return False
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return type(a) is type(b) and a == b


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# ──────────────────────────────────────────────────────────────────────
# History tracking per session
# ──────────────────────────────────────────────────────────────────────
class FeatureHistory:
    """Tracks session.history in seq order."""

    def __init__(self):
        self.events: List[dict] = []

    def add(self, payload: dict) -> None:
        self.events.append(payload)

    def get(self) -> List[dict]:
        return self.events

    def __len__(self) -> int:
        return len(self.events)


# ──────────────────────────────────────────────────────────────────────
# Core time utilities
# ──────────────────────────────────────────────────────────────────────
def _mins_since(event_ts: datetime, past_ts: datetime) -> Optional[int]:
    """
    Whole minutes rounded down: int((event_ts - past_ts).total_seconds()) // 60.
    Returns None if past_ts > event_ts.
    """
    if event_ts.tzinfo is None and past_ts.tzinfo is not None:
        event_ts = event_ts.replace(tzinfo=DHAKA_ZONE)
    elif event_ts.tzinfo is not None and past_ts.tzinfo is None:
        past_ts = past_ts.replace(tzinfo=DHAKA_ZONE)
    delta = (event_ts - past_ts).total_seconds()
    if delta < 0:
        return None
    return int(delta) // 60


def _is_money_event(event_type: str) -> bool:
    """Check if event type is a money-out type."""
    return event_type in MONEY_OUT_TYPES


# ──────────────────────────────────────────────────────────────────────
# 8 Built-in Facts
# ──────────────────────────────────────────────────────────────────────

def builtin_account_balance(
    event_type: str,
    account_id: str,
    session_history: List[dict],
    customer: dict,
    accounts: Dict[str, int],
) -> Optional[int]:
    """
    1. account.balance: int — available balance of account_id just before this event.
    Money-out events only (missing otherwise).
    """
    if not _is_money_event(event_type):
        return None
    if not account_id or not isinstance(accounts, dict):
        return None
    return accounts.get(account_id)


def builtin_txn_hour(ts_str: str, event_type: Optional[str] = None) -> Optional[int]:
    """2. txn.hour: int (0..23) — hour of event.ts in Dhaka time. Money-out events only."""
    if event_type is not None and not _is_money_event(event_type):
        return None
    if not ts_str:
        return None
    return dhaka_time_only(ts_str)


def builtin_txn_geo_is_home(
    event_geo: Optional[str],
    customer_home_geo: Optional[str],
    event_type: str,
) -> Optional[bool]:
    """
    3. txn.geo_is_home: bool — geo == customer.home_geo.
    Money-out events that carry geo (TRANSFER, MFS_CASHOUT); missing on others.
    """
    if event_type not in {"TRANSFER", "MFS_CASHOUT"}:
        return None
    if event_geo is not None and customer_home_geo is not None:
        return event_geo == customer_home_geo
    return None


def builtin_amount_pct_of_monthly_avg(
    amount: Optional[int],
    avg_monthly_out: Optional[int],
) -> Optional[int]:
    """
    4. txn.amount_pct_of_monthly_avg: floor(amount * 100 / max(1, avg_monthly_out)).
    Money-out events only.
    """
    if amount is None or avg_monthly_out is None:
        return None
    return (amount * 100) // max(1, avg_monthly_out)


def builtin_counterparty_is_new(
    first_seen: Optional[str],
) -> Optional[bool]:
    """5. counterparty.is_new: bool — first_seen is None. TRANSFER only."""
    return first_seen is None


def builtin_counterparty_first_seen_days(
    event_ts_str: str,
    first_seen: Optional[str],
) -> Optional[int]:
    """
    6. counterparty.first_seen_days: int — days between Dhaka event date and first_seen date.
    Missing if first_seen is None. TRANSFER only.
    """
    if first_seen is None or not event_ts_str:
        return None
    try:
        event_date = dhaka_date(event_ts_str)
        first_date = date.fromisoformat(first_seen)
        return (event_date - first_date).days
    except (ValueError, TypeError):
        return None


def builtin_counterparty_confirmed_fraud(
    counterparty_account_id: Optional[str],
    session_confirmed_fraud_payees: Set[str],
) -> Optional[bool]:
    """7. counterparty.confirmed_fraud: bool — payee confirmed as fraudster. TRANSFER only."""
    if counterparty_account_id is None:
        return False
    return counterparty_account_id in session_confirmed_fraud_payees


def builtin_counterparty_mins_since_beneficiary_add(
    event_ts_str: str,
    session_history: List[dict],
    customer_id: str,
    counterparty_account_id: Optional[str] = None,
) -> Optional[int]:
    """
    8. counterparty.mins_since_beneficiary_add: full minutes since this customer last
    added this payee (beneficiary.account_id == counterparty.account_id). Missing if never.
    TRANSFER only.
    """
    if not session_history or not event_ts_str or not customer_id or not counterparty_account_id:
        return None

    try:
        event_dt = to_dhaka_ts(event_ts_str)
    except (ValueError, TypeError):
        return None

    for payload in reversed(session_history):
        if payload.get("type") != "BENEFICIARY_ADD":
            continue
        cust_id = get_event_field(payload, "customer.id")
        if cust_id != customer_id:
            continue
        ben_acc = get_event_field(payload, "beneficiary.account_id")
        if ben_acc != counterparty_account_id:
            continue
        past_ts_str = payload.get("ts")
        if not past_ts_str:
            continue
        try:
            past_dt = to_dhaka_ts(past_ts_str)
        except (ValueError, TypeError):
            continue
        mins = _mins_since(event_dt, past_dt)
        if mins is not None:
            return mins
    return None


def compute_builtin_facts(event: dict, session) -> Dict[str, Any]:
    """Compute all 8 built-in facts for the current event."""
    event_type = event.get("type", "")
    ts_str = event.get("ts", "")
    customer = event.get("customer") or {}
    account_id = event.get("account_id", "")
    amount = event.get("amount")

    facts: Dict[str, Any] = {name: None for name in VALID_BUILTIN_FACTS}

    if _is_money_event(event_type):
        facts["account.balance"] = builtin_account_balance(
            event_type, account_id, session.history, customer, session.balances
        )
        facts["txn.hour"] = builtin_txn_hour(ts_str, event_type)
        facts["txn.geo_is_home"] = builtin_txn_geo_is_home(
            event.get("geo"), customer.get("home_geo"), event_type
        )
        facts["txn.amount_pct_of_monthly_avg"] = builtin_amount_pct_of_monthly_avg(
            amount, customer.get("avg_monthly_out")
        )

    if event_type == "TRANSFER":
        cp = event.get("counterparty") or {}
        cp_first_seen = cp.get("first_seen")
        cp_acc_id = cp.get("account_id")
        facts["counterparty.is_new"] = builtin_counterparty_is_new(cp_first_seen)
        facts["counterparty.first_seen_days"] = builtin_counterparty_first_seen_days(
            ts_str, cp_first_seen
        )
        facts["counterparty.confirmed_fraud"] = builtin_counterparty_confirmed_fraud(
            cp_acc_id, session.confirmed_fraud_payees
        )
        facts["counterparty.mins_since_beneficiary_add"] = builtin_counterparty_mins_since_beneficiary_add(
            ts_str, session.history, customer.get("id", ""), cp_acc_id
        )

    return facts


# ──────────────────────────────────────────────────────────────────────
# Declarative Specification of All 49 Features (Rule Language §2)
# ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FeatureSpec:
    kind: str  # "count", "distinct_count", "sum", "max", "latest_field", "mins_since"
    event_types: FrozenSet[str]
    key_path: str
    window_mins: Optional[int]
    include_current: bool
    default: Any
    target_path: Optional[str] = None
    filter_fn: Optional[Callable[[dict], bool]] = None


def _filter_amount_gte_10000(evt: dict) -> bool:
    amt = evt.get("amount")
    return _is_strict_int(amt) and amt >= 10000


def _filter_amount_lte_100(evt: dict) -> bool:
    amt = evt.get("amount")
    return _is_strict_int(amt) and amt <= 100


def _filter_login_failed(evt: dict) -> bool:
    return evt.get("success") is False


def _filter_login_success(evt: dict) -> bool:
    return evt.get("success") is True


def _filter_cp_first_seen_missing(evt: dict) -> bool:
    cp = evt.get("counterparty")
    return isinstance(cp, dict) and cp.get("first_seen") is None


FEATURE_SPECS: Dict[str, FeatureSpec] = {
    "f.agents_90m": FeatureSpec(
        kind="distinct_count",
        event_types=frozenset({"MFS_CASHOUT"}),
        key_path="account_id",
        window_mins=90,
        include_current=True,
        default=0,
        target_path="agent_id",
    ),
    "f.bills_20m": FeatureSpec(
        kind="count",
        event_types=frozenset({"BILL_PAY"}),
        key_path="account_id",
        window_mins=20,
        include_current=False,
        default=0,
    ),
    "f.card_30m": FeatureSpec(
        kind="count",
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=30,
        include_current=False,
        default=0,
    ),
    "f.card_cnt_5m": FeatureSpec(
        kind="count",
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=5,
        include_current=False,
        default=0,
    ),
    "f.card_count_10m": FeatureSpec(
        kind="count",
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=10,
        include_current=False,
        default=0,
    ),
    "f.card_max_120m": FeatureSpec(
        kind="max",
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=120,
        include_current=True,
        default=None,
        target_path="amount",
    ),
    "f.card_max_30m": FeatureSpec(
        kind="max",
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=30,
        include_current=False,
        default=None,
        target_path="amount",
    ),
    "f.card_txn_15m": FeatureSpec(
        kind="count",
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=15,
        include_current=False,
        default=0,
    ),
    "f.cash_count_60m": FeatureSpec(
        kind="count",
        event_types=frozenset({"MFS_CASHOUT"}),
        key_path="customer.id",
        window_mins=60,
        include_current=False,
        default=0,
    ),
    "f.cash_max_45m": FeatureSpec(
        kind="max",
        event_types=frozenset({"MFS_CASHOUT"}),
        key_path="account_id",
        window_mins=45,
        include_current=False,
        default=None,
        target_path="amount",
    ),
    "f.cashouts_10m": FeatureSpec(
        kind="count",
        event_types=frozenset({"MFS_CASHOUT"}),
        key_path="account_id",
        window_mins=10,
        include_current=False,
        default=0,
    ),
    "f.cp_senders_30m": FeatureSpec(
        kind="distinct_count",
        event_types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_mins=30,
        include_current=True,
        default=0,
        target_path="account_id",
    ),
    "f.cust_amt_60m": FeatureSpec(
        kind="sum",
        event_types=frozenset({"TRANSFER", "LOGIN"}),
        key_path="customer.id",
        window_mins=60,
        include_current=False,
        default=0,
        target_path="amount",
    ),
    "f.dev_big_60m": FeatureSpec(
        kind="count",
        event_types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
        key_path="device_id",
        window_mins=60,
        include_current=False,
        default=0,
        filter_fn=_filter_amount_gte_10000,
    ),
    "f.dev_fail_30m": FeatureSpec(
        kind="count",
        event_types=frozenset({"LOGIN"}),
        key_path="device_id",
        window_mins=30,
        include_current=False,
        default=0,
        filter_fn=_filter_login_failed,
    ),
    "f.dev_people_60m": FeatureSpec(
        kind="distinct_count",
        event_types=frozenset({"LOGIN", "TRANSFER"}),
        key_path="device_id",
        window_mins=60,
        include_current=False,
        default=0,
        target_path="customer.id",
    ),
    "f.devices_60m": FeatureSpec(
        kind="distinct_count",
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=60,
        include_current=False,
        default=0,
        target_path="device_id",
    ),
    "f.failed_25m": FeatureSpec(
        kind="count",
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=25,
        include_current=False,
        default=0,
        filter_fn=_filter_login_failed,
    ),
    "f.failed_logins_20m": FeatureSpec(
        kind="count",
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=20,
        include_current=False,
        default=0,
        filter_fn=_filter_login_failed,
    ),
    "f.failed_logins_30m": FeatureSpec(
        kind="count",
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=30,
        include_current=False,
        default=0,
        filter_fn=_filter_login_failed,
    ),
    "f.failed_logins_45m": FeatureSpec(
        kind="count",
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=45,
        include_current=False,
        default=0,
        filter_fn=_filter_login_failed,
    ),
    "f.failed_logins_60m": FeatureSpec(
        kind="count",
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=60,
        include_current=False,
        default=0,
        filter_fn=_filter_login_failed,
    ),
    "f.last_memo": FeatureSpec(
        kind="latest_field",
        event_types=frozenset({"TRANSFER"}),
        key_path="account_id",
        window_mins=None,
        include_current=False,
        default=None,
        target_path="memo",
    ),
    "f.last_out_memo": FeatureSpec(
        kind="latest_field",
        event_types=frozenset({"TRANSFER", "MFS_CASHOUT"}),
        key_path="account_id",
        window_mins=None,
        include_current=False,
        default=None,
        target_path="memo",
    ),
    "f.last_reset_method": FeatureSpec(
        kind="latest_field",
        event_types=frozenset({"PASSWORD_RESET"}),
        key_path="customer.id",
        window_mins=None,
        include_current=False,
        default=None,
        target_path="method",
    ),
    "f.mins_since_device_change": FeatureSpec(
        kind="mins_since",
        event_types=frozenset({"DEVICE_CHANGE"}),
        key_path="customer.id",
        window_mins=None,
        include_current=False,
        default=None,
    ),
    "f.mins_since_fail": FeatureSpec(
        kind="mins_since",
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=None,
        include_current=False,
        default=None,
        filter_fn=_filter_login_failed,
    ),
    "f.mins_since_login": FeatureSpec(
        kind="mins_since",
        event_types=frozenset({"LOGIN"}),
        key_path="customer.id",
        window_mins=None,
        include_current=False,
        default=None,
        filter_fn=_filter_login_success,
    ),
    "f.mins_since_out": FeatureSpec(
        kind="mins_since",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=None,
        include_current=False,
        default=None,
    ),
    "f.mins_since_reset": FeatureSpec(
        kind="mins_since",
        event_types=frozenset({"PASSWORD_RESET"}),
        key_path="customer.id",
        window_mins=None,
        include_current=False,
        default=None,
    ),
    "f.mins_since_sim_swap": FeatureSpec(
        kind="mins_since",
        event_types=frozenset({"SIM_SWAP"}),
        key_path="customer.id",
        window_mins=None,
        include_current=False,
        default=None,
    ),
    "f.new_device": FeatureSpec(
        kind="latest_field",
        event_types=frozenset({"DEVICE_CHANGE"}),
        key_path="customer.id",
        window_mins=None,
        include_current=False,
        default=None,
        target_path="new_device_id",
    ),
    "f.out_cnt_60m": FeatureSpec(
        kind="count",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=60,
        include_current=False,
        default=0,
    ),
    "f.out_count_10m": FeatureSpec(
        kind="count",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=10,
        include_current=False,
        default=0,
    ),
    "f.out_count_15m": FeatureSpec(
        kind="count",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=15,
        include_current=False,
        default=0,
    ),
    "f.out_count_20m": FeatureSpec(
        kind="count",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=20,
        include_current=False,
        default=0,
    ),
    "f.out_count_25m": FeatureSpec(
        kind="count",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=25,
        include_current=False,
        default=0,
    ),
    "f.out_count_30m": FeatureSpec(
        kind="count",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=30,
        include_current=False,
        default=0,
    ),
    "f.out_new_sum_90m": FeatureSpec(
        kind="sum",
        event_types=frozenset({"TRANSFER"}),
        key_path="account_id",
        window_mins=90,
        include_current=False,
        default=0,
        target_path="amount",
        filter_fn=_filter_cp_first_seen_missing,
    ),
    "f.out_sum_30m_inc": FeatureSpec(
        kind="sum",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=30,
        include_current=True,
        default=0,
        target_path="amount",
    ),
    "f.out_sum_15m": FeatureSpec(
        kind="sum",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=15,
        include_current=False,
        default=0,
        target_path="amount",
    ),
    "f.out_sum_30m": FeatureSpec(
        kind="sum",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=30,
        include_current=False,
        default=0,
        target_path="amount",
    ),
    "f.out_sum_60m": FeatureSpec(
        kind="sum",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=60,
        include_current=False,
        default=0,
        target_path="amount",
    ),
    "f.out_sum_90m": FeatureSpec(
        kind="sum",
        event_types=MONEY_OUT_TYPES,
        key_path="account_id",
        window_mins=90,
        include_current=False,
        default=0,
        target_path="amount",
    ),
    "f.payers_60m": FeatureSpec(
        kind="distinct_count",
        event_types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_mins=60,
        include_current=False,
        default=0,
        target_path="account_id",
    ),
    "f.senders_15m": FeatureSpec(
        kind="distinct_count",
        event_types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_mins=15,
        include_current=True,
        default=0,
        target_path="account_id",
    ),
    "f.senders_to_cp_60m": FeatureSpec(
        kind="distinct_count",
        event_types=frozenset({"TRANSFER"}),
        key_path="counterparty.account_id",
        window_mins=60,
        include_current=True,
        default=0,
        target_path="account_id",
    ),
    "f.small_card_10m": FeatureSpec(
        kind="count",
        event_types=frozenset({"CARD_TXN"}),
        key_path="card_id",
        window_mins=10,
        include_current=False,
        default=0,
        filter_fn=_filter_amount_lte_100,
    ),
    "f.tr_max_60m": FeatureSpec(
        kind="max",
        event_types=frozenset({"TRANSFER"}),
        key_path="account_id",
        window_mins=60,
        include_current=False,
        default=None,
        target_path="amount",
    ),
}


def compute_feature(
    feature_name: str,
    current_event: dict,
    session_history: List[dict],
) -> Any:
    """
    Compute a single feature from Rule Language §1.6 & §2.
    Returns None (missing) if feature_name is unknown or current_event lacks the key.
    """
    spec = FEATURE_SPECS.get(feature_name)
    if spec is None:
        return None

    current_key = get_event_field(current_event, spec.key_path)
    if current_key is None:
        # Rule Language §1.6 #3: If the current event has no value at key, feature is missing.
        return None

    cur_ts_str = current_event.get("ts")
    cur_dt: Optional[datetime] = None
    win_start: Optional[datetime] = None
    if cur_ts_str:
        try:
            cur_dt = to_dhaka_ts(cur_ts_str)
            if spec.window_mins is not None:
                win_start = cur_dt - timedelta(minutes=spec.window_mins)
        except (ValueError, TypeError):
            cur_dt = None

    def _matches_event(evt: dict, check_window: bool = True) -> bool:
        if evt.get("type") not in spec.event_types:
            return False
        evt_key = get_event_field(evt, spec.key_path)
        if not _strict_same_key(evt_key, current_key):
            return False
        if spec.filter_fn is not None and not spec.filter_fn(evt):
            return False
        if check_window and spec.window_mins is not None and cur_dt is not None and win_start is not None:
            evt_ts_str = evt.get("ts")
            if not evt_ts_str:
                return False
            try:
                evt_dt = to_dhaka_ts(evt_ts_str)
            except (ValueError, TypeError):
                return False
            if evt_dt < win_start or evt_dt > cur_dt:
                return False
        return True

    # latest_field and mins_since only consider earlier events (session_history in seq order)
    if spec.kind == "latest_field":
        for evt in reversed(session_history):
            if _matches_event(evt, check_window=False):
                return get_event_field(evt, spec.target_path or "")
        return spec.default

    if spec.kind == "mins_since":
        if cur_dt is None:
            return None
        for evt in reversed(session_history):
            if _matches_event(evt, check_window=False):
                evt_ts_str = evt.get("ts")
                if not evt_ts_str:
                    continue
                try:
                    past_dt = to_dhaka_ts(evt_ts_str)
                except (ValueError, TypeError):
                    continue
                mins = _mins_since(cur_dt, past_dt)
                if mins is not None:
                    return mins
        return spec.default

    candidates: List[dict] = [evt for evt in session_history if _matches_event(evt, check_window=True)]
    if spec.include_current and _matches_event(current_event, check_window=False):
        candidates.append(current_event)

    if spec.kind == "count":
        return len(candidates)

    if spec.kind == "distinct_count":
        seen: Set[Tuple[type, Any]] = set()
        for evt in candidates:
            val = get_event_field(evt, spec.target_path or "")
            if val is not None:
                seen.add((type(val), val))
        return len(seen)

    if spec.kind == "sum":
        total = 0
        for evt in candidates:
            val = get_event_field(evt, spec.target_path or "")
            if _is_strict_int(val):
                total += val
        return total

    if spec.kind == "max":
        vals = [
            get_event_field(evt, spec.target_path or "")
            for evt in candidates
        ]
        int_vals = [v for v in vals if _is_strict_int(v)]
        if not int_vals:
            return spec.default
        return max(int_vals)

    return None


def compute_features_for_event(
    feature_names: Set[str],
    current_event: dict,
    session_history: List[dict],
) -> Dict[str, Any]:
    """Compute a dict of requested f.* features for current_event."""
    return {
        fname: compute_feature(fname, current_event, session_history)
        for fname in feature_names
        if fname in VALID_FEATURES
    }


# ──────────────────────────────────────────────────────────────────────
# Standalone per-feature functions (compatible with unit tests)
# ──────────────────────────────────────────────────────────────────────

def _synthetic_current_from_key(
    key_path: str,
    key_val: Any,
    event_type: Optional[str] = None,
    ts: Optional[str] = None,
    current_event: Optional[dict] = None,
) -> dict:
    if current_event is not None:
        return current_event
    evt: dict = {}
    if event_type:
        evt["type"] = event_type
    if ts:
        evt["ts"] = ts
    parts = key_path.split(".")
    cur = evt
    for part in parts[:-1]:
        cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = key_val
    return evt


def _eval_standalone(
    feature_name: str,
    session_history: List[dict],
    key_val: Any,
    include_current: Optional[bool] = None,
    default: Any = None,
    current_event: Optional[dict] = None,
) -> Any:
    spec = FEATURE_SPECS[feature_name]
    cur = _synthetic_current_from_key(
        spec.key_path,
        key_val,
        ts=current_event.get("ts") if current_event else None,
        current_event=current_event,
    )
    if include_current is False or current_event is None:
        # When called without a full current_event, only history contributes
        eff_spec = FeatureSpec(
            kind=spec.kind,
            event_types=spec.event_types,
            key_path=spec.key_path,
            window_mins=spec.window_mins,
            include_current=False if current_event is None else include_current if include_current is not None else spec.include_current,
            default=default if default is not None else spec.default,
            target_path=spec.target_path,
            filter_fn=spec.filter_fn,
        )
        return _compute_with_spec(eff_spec, cur, session_history)
    if include_current is not None and include_current != spec.include_current:
        eff_spec = FeatureSpec(
            kind=spec.kind,
            event_types=spec.event_types,
            key_path=spec.key_path,
            window_mins=spec.window_mins,
            include_current=include_current,
            default=default if default is not None else spec.default,
            target_path=spec.target_path,
            filter_fn=spec.filter_fn,
        )
        return _compute_with_spec(eff_spec, cur, session_history)
    return compute_feature(feature_name, cur, session_history)


def _compute_with_spec(spec: FeatureSpec, current_event: dict, session_history: List[dict]) -> Any:
    # Temporarily evaluate with an explicit FeatureSpec
    current_key = get_event_field(current_event, spec.key_path)
    if current_key is None:
        return None
    cur_ts_str = current_event.get("ts")
    cur_dt: Optional[datetime] = None
    win_start: Optional[datetime] = None
    if cur_ts_str:
        try:
            cur_dt = to_dhaka_ts(cur_ts_str)
            if spec.window_mins is not None:
                win_start = cur_dt - timedelta(minutes=spec.window_mins)
        except (ValueError, TypeError):
            cur_dt = None

    def _matches(evt: dict, check_window: bool = True) -> bool:
        if evt.get("type") not in spec.event_types:
            return False
        evt_key = get_event_field(evt, spec.key_path)
        if not _strict_same_key(evt_key, current_key):
            return False
        if spec.filter_fn is not None and not spec.filter_fn(evt):
            return False
        if check_window and spec.window_mins is not None and cur_dt is not None and win_start is not None:
            evt_ts_str = evt.get("ts")
            if not evt_ts_str:
                return False
            try:
                evt_dt = to_dhaka_ts(evt_ts_str)
            except (ValueError, TypeError):
                return False
            if evt_dt < win_start or evt_dt > cur_dt:
                return False
        return True

    if spec.kind == "latest_field":
        for evt in reversed(session_history):
            if _matches(evt, check_window=False):
                return get_event_field(evt, spec.target_path or "")
        return spec.default

    if spec.kind == "mins_since":
        if cur_dt is None:
            return None
        for evt in reversed(session_history):
            if _matches(evt, check_window=False):
                evt_ts_str = evt.get("ts")
                if not evt_ts_str:
                    continue
                try:
                    past_dt = to_dhaka_ts(evt_ts_str)
                except (ValueError, TypeError):
                    continue
                mins = _mins_since(cur_dt, past_dt)
                if mins is not None:
                    return mins
        return spec.default

    candidates = [evt for evt in session_history if _matches(evt, check_window=True)]
    if spec.include_current and _matches(current_event, check_window=False):
        candidates.append(current_event)

    if spec.kind == "count":
        return len(candidates)
    if spec.kind == "distinct_count":
        seen = set()
        for evt in candidates:
            val = get_event_field(evt, spec.target_path or "")
            if val is not None:
                seen.add((type(val), val))
        return len(seen)
    if spec.kind == "sum":
        return sum(
            v for v in (get_event_field(evt, spec.target_path or "") for evt in candidates)
            if _is_strict_int(v)
        )
    if spec.kind == "max":
        int_vals = [
            v for v in (get_event_field(evt, spec.target_path or "") for evt in candidates)
            if _is_strict_int(v)
        ]
        return max(int_vals) if int_vals else spec.default
    return None


def feature_agents_90m(session_history: List[dict], account_id: str, include_current: bool = True, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.agents_90m", session_history, account_id, include_current, current_event=current_event)


def feature_bills_20m(session_history: List[dict], account_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.bills_20m", session_history, account_id, include_current, current_event=current_event)


def feature_card_30m(session_history: List[dict], card_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.card_30m", session_history, card_id, include_current, current_event=current_event)


def feature_card_cnt_5m(session_history: List[dict], card_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.card_cnt_5m", session_history, card_id, include_current, current_event=current_event)


def feature_card_count_10m(session_history: List[dict], card_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.card_count_10m", session_history, card_id, include_current, current_event=current_event)


def feature_card_max_120m(session_history: List[dict], card_id: str, include_current: bool = True, default: Any = None, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.card_max_120m", session_history, card_id, include_current, default=default, current_event=current_event)


def feature_card_max_30m(session_history: List[dict], card_id: str, include_current: bool = False, default: Any = None, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.card_max_30m", session_history, card_id, include_current, default=default, current_event=current_event)


def feature_card_txn_15m(session_history: List[dict], card_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.card_txn_15m", session_history, card_id, include_current, current_event=current_event)


def feature_cash_count_60m(session_history: List[dict], customer_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.cash_count_60m", session_history, customer_id, include_current, current_event=current_event)


def feature_cash_max_45m(session_history: List[dict], account_id: str, include_current: bool = False, default: Any = None, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.cash_max_45m", session_history, account_id, include_current, default=default, current_event=current_event)


def feature_cashouts_10m(session_history: List[dict], account_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.cashouts_10m", session_history, account_id, include_current, current_event=current_event)


def feature_cp_senders_30m(session_history: List[dict], counterparty_account_id: str, include_current: bool = True, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.cp_senders_30m", session_history, counterparty_account_id, include_current, current_event=current_event)


def feature_cust_amt_60m(session_history: List[dict], customer_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.cust_amt_60m", session_history, customer_id, include_current, current_event=current_event)


def feature_dev_big_60m(session_history: List[dict], device_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.dev_big_60m", session_history, device_id, include_current, current_event=current_event)


def feature_dev_fail_30m(session_history: List[dict], device_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.dev_fail_30m", session_history, device_id, include_current, current_event=current_event)


def feature_dev_people_60m(session_history: List[dict], device_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.dev_people_60m", session_history, device_id, include_current, current_event=current_event)


def feature_devices_60m(session_history: List[dict], customer_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.devices_60m", session_history, customer_id, include_current, current_event=current_event)


def feature_failed_25m(session_history: List[dict], customer_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.failed_25m", session_history, customer_id, include_current, current_event=current_event)


def feature_failed_logins_20m(session_history: List[dict], customer_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.failed_logins_20m", session_history, customer_id, False, current_event=current_event)


def feature_failed_logins_30m(session_history: List[dict], customer_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.failed_logins_30m", session_history, customer_id, False, current_event=current_event)


def feature_failed_logins_45m(session_history: List[dict], customer_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.failed_logins_45m", session_history, customer_id, False, current_event=current_event)


def feature_failed_logins_60m(session_history: List[dict], customer_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.failed_logins_60m", session_history, customer_id, False, current_event=current_event)


def feature_last_memo(session_history: List[dict], account_id: Optional[str] = None, current_event: Optional[dict] = None) -> Optional[str]:
    if account_id is None and current_event is None:
        # Infer account_id from last matching transfer if not given
        for evt in reversed(session_history):
            if evt.get("type") == "TRANSFER":
                return evt.get("memo")
        return None
    return _eval_standalone("f.last_memo", session_history, account_id, False, current_event=current_event)


def feature_last_out_memo(session_history: List[dict], account_id: Optional[str] = None, current_event: Optional[dict] = None) -> Optional[str]:
    if account_id is None and current_event is None:
        for evt in reversed(session_history):
            if evt.get("type") in {"TRANSFER", "MFS_CASHOUT"}:
                return evt.get("memo")
        return None
    return _eval_standalone("f.last_out_memo", session_history, account_id, False, current_event=current_event)


def feature_last_reset_method(session_history: List[dict], customer_id: str, current_event: Optional[dict] = None) -> Optional[str]:
    return _eval_standalone("f.last_reset_method", session_history, customer_id, False, current_event=current_event)


def feature_mins_since_device_change(session_history: List[dict], customer_id: str, ts_str: Optional[str] = None, current_event: Optional[dict] = None) -> Optional[int]:
    cur = current_event or ({"ts": ts_str, "customer": {"id": customer_id}} if ts_str else None)
    return _eval_standalone("f.mins_since_device_change", session_history, customer_id, False, current_event=cur)


def feature_mins_since_fail(session_history: List[dict], customer_id: str, ts_str: Optional[str] = None, current_event: Optional[dict] = None) -> Optional[int]:
    cur = current_event or ({"ts": ts_str, "customer": {"id": customer_id}} if ts_str else None)
    return _eval_standalone("f.mins_since_fail", session_history, customer_id, False, current_event=cur)


def feature_mins_since_login(session_history: List[dict], customer_id: str, ts_str: Optional[str] = None, current_event: Optional[dict] = None) -> Optional[int]:
    cur = current_event or ({"ts": ts_str, "customer": {"id": customer_id}} if ts_str else None)
    return _eval_standalone("f.mins_since_login", session_history, customer_id, False, current_event=cur)


def feature_mins_since_out(session_history: List[dict], account_id: str, ts_str: Optional[str] = None, current_event: Optional[dict] = None) -> Optional[int]:
    cur = current_event or ({"ts": ts_str, "account_id": account_id} if ts_str else None)
    return _eval_standalone("f.mins_since_out", session_history, account_id, False, current_event=cur)


def feature_mins_since_reset(session_history: List[dict], customer_id: str, ts_str: Optional[str] = None, current_event: Optional[dict] = None) -> Optional[int]:
    cur = current_event or ({"ts": ts_str, "customer": {"id": customer_id}} if ts_str else None)
    return _eval_standalone("f.mins_since_reset", session_history, customer_id, False, current_event=cur)


def feature_mins_since_sim_swap(session_history: List[dict], customer_id: str, ts_str: Optional[str] = None, current_event: Optional[dict] = None) -> Optional[int]:
    cur = current_event or ({"ts": ts_str, "customer": {"id": customer_id}} if ts_str else None)
    return _eval_standalone("f.mins_since_sim_swap", session_history, customer_id, False, current_event=cur)


def feature_new_device(session_history: List[dict], customer_id: str, current_event: Optional[dict] = None) -> Optional[str]:
    return _eval_standalone("f.new_device", session_history, customer_id, False, current_event=current_event)


def feature_out_cnt_60m(session_history: List[dict], account_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_cnt_60m", session_history, account_id, include_current, current_event=current_event)


def feature_out_count_10m(session_history: List[dict], account_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_count_10m", session_history, account_id, False, current_event=current_event)


def feature_out_count_15m(session_history: List[dict], account_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_count_15m", session_history, account_id, False, current_event=current_event)


def feature_out_count_20m(session_history: List[dict], account_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_count_20m", session_history, account_id, False, current_event=current_event)


def feature_out_count_25m(session_history: List[dict], account_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_count_25m", session_history, account_id, False, current_event=current_event)


def feature_out_count_30m(session_history: List[dict], account_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_count_30m", session_history, account_id, False, current_event=current_event)


def feature_out_new_sum_90m(session_history: List[dict], account_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_new_sum_90m", session_history, account_id, include_current, current_event=current_event)


def feature_out_sum_30m_inc(session_history: List[dict], account_id: str, include_current: bool = True, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_sum_30m_inc", session_history, account_id, include_current, current_event=current_event)


def feature_out_sum_15m(session_history: List[dict], account_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_sum_15m", session_history, account_id, False, current_event=current_event)


def feature_out_sum_30m(session_history: List[dict], account_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_sum_30m", session_history, account_id, False, current_event=current_event)


def feature_out_sum_60m(session_history: List[dict], account_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_sum_60m", session_history, account_id, False, current_event=current_event)


def feature_out_sum_90m(session_history: List[dict], account_id: str, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.out_sum_90m", session_history, account_id, False, current_event=current_event)


def feature_payers_60m(session_history: List[dict], counterparty_account_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.payers_60m", session_history, counterparty_account_id, include_current, current_event=current_event)


def feature_senders_15m(session_history: List[dict], counterparty_account_id: str, include_current: bool = True, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.senders_15m", session_history, counterparty_account_id, include_current, current_event=current_event)


def feature_senders_to_cp_60m(session_history: List[dict], counterparty_account_id: str, include_current: bool = True, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.senders_to_cp_60m", session_history, counterparty_account_id, include_current, current_event=current_event)


def feature_small_card_10m(session_history: List[dict], card_id: str, include_current: bool = False, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.small_card_10m", session_history, card_id, include_current, current_event=current_event)


def feature_tr_max_60m(session_history: List[dict], account_id: str, include_current: bool = False, default: Any = None, current_event: Optional[dict] = None) -> Optional[int]:
    return _eval_standalone("f.tr_max_60m", session_history, account_id, include_current, default=default, current_event=current_event)


# ──────────────────────────────────────────────────────────────────────
# FeatureExtractor class (kept clean for backward compatibility)
# ──────────────────────────────────────────────────────────────────────
class FeatureExtractor:
    """Extracts and maintains real-time features from the event stream."""

    def __init__(self):
        self.valid_builtin_facts = VALID_BUILTIN_FACTS
        self.valid_features = VALID_FEATURES
        self.valid_event_fields = VALID_EVENT_FIELDS
        self.sessions: Dict[str, dict] = {}

    def _get_or_create_session(self, session_id: str) -> dict:
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "history": [],
                "config": None,
                "confirmed_fraud_payees": set(),
                "balances": {},
            }
        return self.sessions[session_id]

    def on_session_start(self, session_id: str, config: dict) -> None:
        session = self._get_or_create_session(session_id)
        session["config"] = config
        session["history"] = []
        session["confirmed_fraud_payees"] = set()
        session["balances"] = {
            acc["account_id"]: acc["balance"]
            for acc in config.get("accounts", [])
            if isinstance(acc, dict) and "account_id" in acc
        }

    def on_event(
        self,
        session_id: str,
        payload: dict,
        status_code: int,
        response_body: dict,
    ) -> None:
        session = self._get_or_create_session(session_id)
        session["history"].append(payload)

    def get_features(self, session_id: str, entity_type: str = "", entity_id: str = "") -> dict:
        session = self._get_or_create_session(session_id)
        history = session.get("history", [])
        if not history:
            result: Dict[str, Any] = {f: None for f in self.valid_builtin_facts}
            result.update({f: None for f in self.valid_features})
            return result

        latest = history[-1]
        prior = history[:-1]

        class _SessView:
            def __init__(self, s, h):
                self.history = h
                self.balances = s.get("balances", {})
                self.confirmed_fraud_payees = s.get("confirmed_fraud_payees", set())

        facts = compute_builtin_facts(latest, _SessView(session, prior))
        feats = compute_features_for_event(set(self.valid_features), latest, prior)
        facts.update(feats)
        return facts


feature_extractor = FeatureExtractor()
