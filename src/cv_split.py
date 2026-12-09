from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from src import config as _config  # noqa: F401 - ensures W:\ env config on import


class LeakageError(AssertionError):
    """Raised when a temporal cutoff or feature boundary anti-leakage check fails."""


STAGE_TIME_COLS: tuple[str, ...] = (
    "occupy_time",
    "pack_time",
    "preshpp_time",
    "closebox_time",
    "start_time",
    "task_finish_time",
    "sending_time",
    "goods_send_time",
    "combine_pkg_send_time",
    "fillcarshpp_time",
    "fillcarcmplt_time",
    "plantakeoff_time",
    "takeoff_time",
    "arrived_unload_place_time",
    "tran_arrival_time",
    "customs_clear_time",
    "outbound_transfer_time",
    "fully_released_time",
    "arrive_time",
    "noa",
    "arriving_gha",
    "stocked",
    "out_of_stock",
    "waiting_for_pick_up",
    "arriving_lm_hub",
    "fm_arrive_time",
    "fm_collect_time",
    "accept_time",
    "outsend_time",
    "shpp_time",
    "merchant_shpp_time",
    "subfillcar_time",
    "mainreceive_time",
    "subpack_time",
    "subclosebox_time",
    "subarrive_time",
    "status_7_time",
    "status_8_time",
    "wait_for_collect_time",
    "collectsign_time",
    "outsendcollectsign_time",
    "sub_transport_time_parsed",
    "sign_time",
)

FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset(STAGE_TIME_COLS) | {"pkg_no", "y_total_hours"}


@dataclass(frozen=True)
class SplitSpec:
    name: str
    t_cut: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    is_primary: bool = False

    def __post_init__(self) -> None:
        t_cut_ts = pd.Timestamp(self.t_cut)
        val_start_ts = pd.Timestamp(self.val_start)
        val_end_ts = pd.Timestamp(self.val_end)
        if not (t_cut_ts <= val_start_ts < val_end_ts):
            raise ValueError(
                f"Invalid SplitSpec {self.name!r}: require t_cut <= val_start < val_end, "
                f"got t_cut={t_cut_ts}, val_start={val_start_ts}, val_end={val_end_ts}"
            )
        object.__setattr__(self, "t_cut", t_cut_ts)
        object.__setattr__(self, "val_start", val_start_ts)
        object.__setattr__(self, "val_end", val_end_ts)


def get_temporal_splits(include_aug: bool = True) -> list[SplitSpec]:
    """Return non-overlapping 9-day temporal CV splits matching test's 9-day horizon."""
    splits: list[SplitSpec] = []
    if include_aug:
        splits.append(
            SplitSpec(
                name="roll_aug25",
                t_cut=pd.Timestamp("2026-08-25 00:00:00"),
                val_start=pd.Timestamp("2026-08-25 00:00:00"),
                val_end=pd.Timestamp("2026-09-03 00:00:00"),
                is_primary=False,
            )
        )
    splits.extend(
        [
            SplitSpec(
                name="roll_sep03",
                t_cut=pd.Timestamp("2026-09-03 00:00:00"),
                val_start=pd.Timestamp("2026-09-03 00:00:00"),
                val_end=pd.Timestamp("2026-09-12 00:00:00"),
                is_primary=False,
            ),
            SplitSpec(
                name="hold_sep12",
                t_cut=pd.Timestamp("2026-09-12 00:00:00"),
                val_start=pd.Timestamp("2026-09-12 00:00:00"),
                val_end=pd.Timestamp("2026-09-21 00:00:00"),
                is_primary=True,
            ),
        ]
    )
    return splits


def get_primary_split() -> SplitSpec:
    """Return the primary 9-day holdout split (hold_sep12)."""
    for sp in get_temporal_splits(include_aug=False):
        if sp.is_primary:
            return sp
    raise RuntimeError("Primary split not configured")


def _coerce_dt_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        raise ValueError(f"Missing required timestamp column {col!r}")
    s = df[col]
    if not pd.api.types.is_datetime64_any_dtype(s):
        s = pd.to_datetime(s, errors="raise")
    if s.isna().any():
        raise ValueError(f"Timestamp column {col!r} contains null/NaT values")
    return s


def filter_train_by_cutoff(df: pd.DataFrame, t_cut: str | pd.Timestamp) -> pd.DataFrame:
    """Strictly filter training/historical data to rows fully observed before t_cut."""
    t_cut_ts = pd.Timestamp(t_cut)
    sign_ts = _coerce_dt_series(df, "sign_time")
    mask = sign_ts < t_cut_ts
    if "pay_time" in df.columns:
        pay_ts = _coerce_dt_series(df, "pay_time")
        mask &= pay_ts < t_cut_ts
    if "issue_time" in df.columns:
        issue_ts = _coerce_dt_series(df, "issue_time")
        mask &= issue_ts < t_cut_ts
    return df.loc[mask].copy()


def get_val_slice(
    df: pd.DataFrame,
    val_start: str | pd.Timestamp,
    val_end: str | pd.Timestamp,
) -> pd.DataFrame:
    """Slice validation window strictly by pay_time in [val_start, val_end) with 100% uncensored ground truth."""
    vs = pd.Timestamp(val_start)
    ve = pd.Timestamp(val_end)
    if not (vs < ve):
        raise ValueError(f"Invalid validation window: val_start={vs} must be < val_end={ve}")
    pay_ts = _coerce_dt_series(df, "pay_time")
    mask = (pay_ts >= vs) & (pay_ts < ve)
    return df.loc[mask].copy()


def assert_no_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    t_cut: str | pd.Timestamp,
    val_start: str | pd.Timestamp | None = None,
    val_end: str | pd.Timestamp | None = None,
    expected_carriers: int | None = None,
) -> None:
    """Runtime anti-leakage assertions on train/validation splits."""
    if len(train_df) == 0:
        raise LeakageError("train_df is empty")
    if len(val_df) == 0:
        raise LeakageError("val_df is empty")

    t_cut_ts = pd.Timestamp(t_cut)

    try:
        tr_sign = _coerce_dt_series(train_df, "sign_time")
        tr_pay = _coerce_dt_series(train_df, "pay_time")
        tr_issue = _coerce_dt_series(train_df, "issue_time") if "issue_time" in train_df.columns else None
        va_pay = _coerce_dt_series(val_df, "pay_time")
        va_sign = _coerce_dt_series(val_df, "sign_time") if "sign_time" in val_df.columns else None
    except ValueError as exc:
        raise LeakageError(str(exc)) from exc

    if not bool((tr_sign < t_cut_ts).all()):
        n_bad = int((tr_sign >= t_cut_ts).sum())
        raise LeakageError(f"train_df has {n_bad} rows with sign_time >= t_cut ({t_cut_ts})")
    if not bool((tr_pay < t_cut_ts).all()):
        n_bad = int((tr_pay >= t_cut_ts).sum())
        raise LeakageError(f"train_df has {n_bad} rows with pay_time >= t_cut ({t_cut_ts})")
    if tr_issue is not None and not bool((tr_issue < t_cut_ts).all()):
        n_bad = int((tr_issue >= t_cut_ts).sum())
        raise LeakageError(f"train_df has {n_bad} rows with issue_time >= t_cut ({t_cut_ts})")

    if not bool((va_pay >= t_cut_ts).all()):
        n_bad = int((va_pay < t_cut_ts).sum())
        raise LeakageError(f"val_df has {n_bad} rows with pay_time < t_cut ({t_cut_ts})")

    if val_start is not None:
        vs = pd.Timestamp(val_start)
        if not bool((va_pay >= vs).all()):
            raise LeakageError(f"val_df has rows with pay_time < val_start ({vs})")
    if val_end is not None:
        ve = pd.Timestamp(val_end)
        if not bool((va_pay < ve).all()):
            raise LeakageError(f"val_df has rows with pay_time >= val_end ({ve})")

    if va_sign is not None and not bool((va_sign >= t_cut_ts).all()):
        n_bad = int((va_sign < t_cut_ts).sum())
        raise LeakageError(f"val_df has {n_bad} rows with sign_time < t_cut ({t_cut_ts}) (possible censoring/time inversion)")

    if "pkg_no" in train_df.columns and "pkg_no" in val_df.columns:
        if train_df["pkg_no"].duplicated().any():
            raise LeakageError("train_df contains duplicate pkg_no")
        if val_df["pkg_no"].duplicated().any():
            raise LeakageError("val_df contains duplicate pkg_no")
        overlap = pd.Index(train_df["pkg_no"]).intersection(pd.Index(val_df["pkg_no"]))
        if len(overlap) > 0:
            raise LeakageError(f"train_df and val_df share {len(overlap)} overlapping pkg_no values")

    if expected_carriers is not None and "lgs_company_nm" in val_df.columns:
        n_carriers = int(val_df["lgs_company_nm"].nunique())
        if n_carriers != expected_carriers:
            raise LeakageError(f"val_df has {n_carriers} carriers, expected {expected_carriers}")


def assert_no_stage_features(feature_cols: Iterable[str]) -> None:
    """Reject any per-package post-inflow stage timestamps or target/ID columns in feature lists."""
    bad = sorted(set(feature_cols) & FORBIDDEN_FEATURE_COLS)
    if bad:
        raise LeakageError(f"Forbidden stage/target/ID columns found in features: {bad}")
