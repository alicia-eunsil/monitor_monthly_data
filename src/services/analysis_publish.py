from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from src.config import DatasetConfig, GYEONGGI_SIGUNGU, TARGET_REGIONS, datasets_for_scope, default_end_period_by_prd_se
from src.core.formatters import fmt_period
from src.services.analysis_summary import (
    PERIOD_MONTHS, SERIES_KEYS, add_comparisons, build_gyeonggi_annual_trend, build_summary,
)
from src.transform import _to_timestamp, normalize_records

SCOPES = ("province", "gyeonggi31")
ROW_KEYS = SERIES_KEYS + ["period"]
REVISION_COLUMNS = ["value", "unit", "region_code", "indicator_code", "category_code"]
SOURCE_COLUMNS = [
    "dataset_key", "dataset_title", "region_name", "region_code", "indicator_name", "indicator_code",
    "category_name", "category_code", "prd_se", "period", "unit", "value",
]
START_OVERRIDES = {"DT_1DA7095S": "199903", "DT_1DA7146S": "199906"}
MAX_FILE_BYTES = 800_000
PARTIAL_FAILURE_EXIT = 3
GYEONGGI_TREND_PATH = "summary/province/activity/gyeonggi_annual_trend.json"


class CollectionError(ValueError):
    pass


def configured_datasets(pilot: bool = False) -> list[tuple[str, DatasetConfig]]:
    datasets = [
        (scope, replace(config, start_prd_de=START_OVERRIDES.get(config.tbl_id, config.start_prd_de)))
        for scope in SCOPES for config in datasets_for_scope(scope)
    ]
    if pilot:
        return [(scope, replace(config, obj_l1="31")) for scope, config in datasets
                if scope == "province" and config.key == "activity"]
    return datasets


def _period_code(period: pd.Timestamp, frequency: str) -> str:
    position = (period.month - 1) // PERIOD_MONTHS[frequency] + 1
    return f"{period.year}{position:02d}"


def _stable(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(ROW_KEYS, ignore_index=True)


def _observations(frame: pd.DataFrame) -> pd.DataFrame:
    source = frame[SOURCE_COLUMNS].copy()
    source["period"] = pd.to_datetime(source["period"], format="%Y-%m-%d")
    source["value"] = source["value"].map(float)
    return _stable(source)


def _read_history(root: Path, prefix: str, metadata: dict) -> pd.DataFrame:
    frames = []
    for entry in metadata.get("files", []):
        path = entry["path"]
        allowed = (f"datasets/{prefix}/history/",) if entry["kind"] == "history" else (
            f"datasets/{prefix}/", f"summary/{prefix}/",
        )
        if not path.startswith(allowed) or ".." in Path(path).parts:
            raise CollectionError("invalid_output_path")
        content = (root / path).read_bytes()
        if sha256(content).hexdigest() != entry["sha256"]:
            raise CollectionError("output_checksum_mismatch")
        if entry["kind"] != "history":
            continue
        frame = pd.read_csv(root / path, dtype=str, keep_default_na=False, usecols=SOURCE_COLUMNS)
        frames.append(_observations(frame))
    if not frames:
        if metadata.get("last_success_at"):
            raise CollectionError("missing_history")
        return pd.DataFrame(columns=SOURCE_COLUMNS)
    history = _stable(pd.concat(frames, ignore_index=True))
    if history.duplicated(ROW_KEYS).any() or len(history) != metadata["row_count"]:
        raise CollectionError("invalid_history")
    return history


def _validate(incoming: pd.DataFrame, previous: pd.DataFrame, config: DatasetConfig,
              scope: str, start: pd.Timestamp, end: pd.Timestamp, pilot: bool,
              source_missing: pd.DataFrame) -> None:
    frequency = config.prd_se
    latest = incoming["period"].max()
    if incoming["period"].min() != start or latest > end:
        raise CollectionError("unexpected_period_coverage")
    expected = pd.date_range(start=start, end=latest, freq=pd.DateOffset(months=PERIOD_MONTHS[frequency]))
    if set(incoming["period"]) != set(expected):
        raise CollectionError("missing_or_invalid_periods")
    if not np.isfinite(incoming["value"]).all():
        raise CollectionError("invalid_observation_value")
    _validate_units(incoming, config)
    if not previous.empty:
        previous_latest = previous["period"].max()
        if latest < previous_latest:
            raise CollectionError("latest_period_regressed")
        overlap = previous.loc[previous["period"].between(start, latest), ROW_KEYS]
        if not pd.MultiIndex.from_frame(overlap).isin(pd.MultiIndex.from_frame(incoming[ROW_KEYS])).all():
            raise CollectionError("missing_existing_observations")
    review_periods = [latest] if previous.empty else expected[expected > previous["period"].max()]
    observed = incoming if previous.empty else pd.concat([previous, incoming], ignore_index=True)
    for period in review_periods:
        baseline_dates = [
            period - pd.DateOffset(years=1),
            period - pd.DateOffset(months=PERIOD_MONTHS[frequency]),
        ]
        baseline = observed[observed["period"].isin(baseline_dates)]
        current = incoming[incoming["period"].eq(period)]
        declared_missing = source_missing[source_missing["period"].eq(period)]
        active = baseline.groupby(SERIES_KEYS)["period"].nunique()
        stable_series = active[active.eq(len(set(baseline_dates)))].index
        if not stable_series.isin(
            pd.MultiIndex.from_frame(pd.concat([current[SERIES_KEYS], declared_missing[SERIES_KEYS]]))
        ).all():
            raise CollectionError("missing_previously_reported_series")
    recent = incoming[incoming["period"].eq(latest)]
    expected_regions = {"경기도"} if pilot else set(GYEONGGI_SIGUNGU if scope == "gyeonggi31" else TARGET_REGIONS)
    if not expected_regions.issubset(set(recent["region_name"])):
        raise CollectionError("missing_latest_regions")
    if config.key == "activity":
        item_codes = set(config.itm_id.strip("+").split("+"))
        if frequency == "H":
            item_codes -= {"T9", "T10"}
        for _, region in recent.groupby("region_name"):
            if not item_codes.issubset(set(region["indicator_code"])):
                raise CollectionError("missing_activity_indicators")


def _validate_units(frame: pd.DataFrame, config: DatasetConfig) -> None:
    units = frame["unit"].str.replace(r"\s+", "", regex=True).str.lower()
    rate_units = units.isin({"%", "％", "percent", "percentage"})
    count_units = units.isin({"명", "천명", "만명", "persons", "person", "thousandpersons", "1,000persons", "1000persons"})
    if config.key == "activity":
        rate_codes = {"T6", "T7", "T8", "T11"} if config.prd_se == "H" else {
            "T60", "T80", "T90", "T100",
        }
        expected_rate = frame["indicator_code"].isin(rate_codes)
        valid = ((expected_rate & rate_units & frame["value"].between(0, 100))
                 | (~expected_rate & count_units & frame["value"].ge(0)))
        if config.prd_se == "H":
            is_rse = frame["indicator_code"].isin({"T9", "T10"})
            valid = valid.where(~is_rse, (rate_units | units.eq("")) & frame["value"].ge(0))
    else:
        valid = (count_units & frame["value"].ge(0)) | (rate_units & frame["value"].between(0, 100))
    if not valid.all():
        raise CollectionError("unexpected_unit_or_value_range")


def _json_bytes(payload: dict) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _summary_bytes(payload: dict) -> bytes:
    return pd.Series(payload, dtype=object).to_json(
        force_ascii=False, indent=2, date_format="iso", double_precision=15,
    ).encode("utf-8") + b"\n"


def _file_parts(frame: pd.DataFrame, base: str, kind: str, files: dict, *, partition: bool = True) -> None:
    data = frame.to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\n").encode("utf-8")
    if len(data) <= MAX_FILE_BYTES:
        files[f"{base}.csv"] = (kind, len(frame), data)
    elif partition and frame["region_name"].nunique() > 1:
        for region, group in frame.groupby("region_name", sort=True):
            _file_parts(group, f"{base}/{region}", kind, files, partition=False)
    elif len(frame) > 1:
        midpoint = len(frame) // 2
        _file_parts(frame.iloc[:midpoint], f"{base}-a", kind, files, partition=False)
        _file_parts(frame.iloc[midpoint:], f"{base}-b", kind, files, partition=False)
    else:
        raise CollectionError("observation_exceeds_file_limit")


def _build_files(history: pd.DataFrame, prefix: str, config: DatasetConfig) -> dict:
    history = add_comparisons(history, config.prd_se)
    files: dict = {}
    for year, year_frame in history.groupby(history["period"].dt.year, sort=True):
        _file_parts(year_frame, f"datasets/{prefix}/history/{year}", "history", files)
    latest = history["period"].max()
    _file_parts(history[history["period"].eq(latest)], f"datasets/{prefix}/latest", "latest", files)
    summary = build_summary(history, config.prd_se, config.key)
    summary["source_table"] = config.tbl_id
    summary["first_period"] = fmt_period(history["period"].min(), config.prd_se)
    content = _summary_bytes(summary)
    if len(content) > MAX_FILE_BYTES:
        for key, region_key in (("series", "region_name"), ("new_records", "지역"),
                                ("rate_factor_decomposition", "region_name")):
            rows = pd.DataFrame(summary.pop(key, []))
            if rows.empty:
                continue
            for region, group in rows.groupby(region_key, sort=True):
                for part, offset in enumerate(range(0, len(group), 100), start=1):
                    records = group.iloc[offset:offset + 100].to_dict("records")
                    data = _summary_bytes({"latest_period": summary["latest_period"], key: records})
                    if len(data) > MAX_FILE_BYTES:
                        raise CollectionError("summary_part_exceeds_file_limit")
                    files[f"summary/{prefix}/{key}/{region}-{part}.json"] = ("summary_part", len(records), data)
        summary["parts"] = sorted(path for path in files if path.startswith("summary/"))
        content = _summary_bytes(summary)
    files[f"summary/{prefix}/latest.json"] = ("summary", None, content)
    if prefix == "province/activity" and history["region_name"].eq("경기도").any():
        trend = _summary_bytes(build_gyeonggi_annual_trend(history, config.tbl_id))
        if len(trend) > MAX_FILE_BYTES:
            raise CollectionError("annual_trend_exceeds_file_limit")
        files[GYEONGGI_TREND_PATH] = ("annual_trend", None, trend)
    return files


def _write_if_changed(path: Path, data: bytes) -> None:
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(data)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _dataset_metadata(scope: str, config: DatasetConfig) -> dict:
    return {
        "scope": scope,
        "dataset": config.key,
        "title": config.title,
        "org_id": config.org_id,
        "table_id": config.tbl_id,
        "source_url": f"https://kosis.kr/statHtml/statHtml.do?orgId={config.org_id}&tblId={config.tbl_id}",
        "frequency": config.prd_se,
        "status": "not_collected",
        "data_changed": None,
        "row_count": 0,
        "last_attempt_at": None,
        "last_success_at": None,
        "last_data_change_at": None,
        "first_period": None,
        "latest_period": None,
        "files": [],
    }


def initial_manifest(mode: str, datasets: list[tuple[str, DatasetConfig]]) -> dict:
    return {
        "schema_version": 1,
        "mode": mode,
        "datasets": {f"{scope}/{config.key}": _dataset_metadata(scope, config) for scope, config in datasets},
    }


def publish(root: Path, fetch: Callable[[DatasetConfig, str], list[dict]], *,
            pilot: bool = False, full: bool = False, sample: bool = False,
            dataset: str | None = None,
            end_period: Callable[[str], str] = default_end_period_by_prd_se) -> dict:
    manifest_path = root / "manifest.json"
    mode = "public_sample" if sample else "gyeonggi_pilot" if pilot else "all_datasets"
    if sample and not pilot:
        raise ValueError("public_sample_requires_pilot")
    datasets = configured_datasets(pilot)
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists()
                else initial_manifest(mode, datasets))
    if manifest["mode"] != mode or manifest["schema_version"] != 1:
        raise ValueError("manifest_mode_or_schema_mismatch")
    if dataset:
        datasets = [(scope, cfg) for scope, cfg in datasets if f"{scope}/{cfg.key}" == dataset]
        if not datasets:
            raise ValueError("unknown_dataset")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    obsolete: list[Path] = []
    for scope, config in datasets:
        prefix = f"{scope}/{config.key}"
        metadata = manifest["datasets"].setdefault(prefix, _dataset_metadata(scope, config))
        metadata.update(last_attempt_at=now, data_changed=None, new_rows=0, revised_rows=0)
        try:
            previous = _read_history(root, prefix, metadata)
            start = _to_timestamp(config.start_prd_de, config.prd_se)
            if not full and not previous.empty:
                start = max(start, previous["period"].max() - pd.DateOffset(years=2))
            end_code = end_period(config.prd_se)
            end = _to_timestamp(end_code, config.prd_se)
            request = replace(config, start_prd_de=_period_code(start, config.prd_se), output_fields="")
            records = fetch(request, end_code)
            normalized = normalize_records(config, records, scope, reject_conflicting_duplicates=True)
            if normalized.empty:
                raise CollectionError("empty_or_unreadable_response")
            incoming = _observations(normalized)
            marked_missing = [
                {**record, "DT": "0"} for record in records
                if str(record.get("DT", "")).strip() == "-"
            ]
            source_missing = normalize_records(config, marked_missing, scope, reject_conflicting_duplicates=True)
            if source_missing.empty:
                source_missing = incoming.iloc[0:0]
            source_missing = source_missing.loc[
                ~pd.MultiIndex.from_frame(source_missing[ROW_KEYS]).isin(pd.MultiIndex.from_frame(incoming[ROW_KEYS]))
            ]
            _validate(incoming, previous, config, scope, start, end, pilot, source_missing)

            existing = previous.set_index(ROW_KEYS)
            candidate = incoming.set_index(ROW_KEYS)
            added = int((~candidate.index.isin(existing.index)).sum())
            common = candidate.index.intersection(existing.index)
            revised = int(candidate.loc[common, REVISION_COLUMNS].ne(
                existing.loc[common, REVISION_COLUMNS]
            ).any(axis=1).sum())
            if added or revised:
                kept = previous.loc[~existing.index.isin(candidate.index)]
                history = incoming if kept.empty else _stable(pd.concat([kept, incoming], ignore_index=True))
                files = _build_files(history, prefix, config)
            else:
                history = previous
                files = {}
                if (prefix == "province/activity" and history["region_name"].eq("경기도").any()
                        and not any(entry["path"] == GYEONGGI_TREND_PATH for entry in metadata["files"])):
                    trend = build_gyeonggi_annual_trend(history, config.tbl_id)
                    content = _summary_bytes(trend)
                    if len(content) > MAX_FILE_BYTES:
                        raise CollectionError("annual_trend_exceeds_file_limit")
                    files[GYEONGGI_TREND_PATH] = ("annual_trend", None, content)
        except Exception as error:
            reason = str(error) if isinstance(error, CollectionError) else (
                "conflicting_duplicate_observations" if isinstance(error, ValueError)
                and str(error) == "conflicting_duplicate_observations" else type(error).__name__
            )
            metadata.update(status="failed", error=reason)
            print(f"[FAILED] {prefix}: {reason}")
            continue

        if files:
            current_files = [] if added or revised else list(metadata["files"])
            for path, (kind, count, content) in sorted(files.items()):
                _write_if_changed(root / path, content)
                current_files.append({
                    "path": path, "kind": kind, "rows": count, "bytes": len(content),
                    "sha256": sha256(content).hexdigest(),
                })
            if added or revised:
                obsolete.extend(root / entry["path"] for entry in metadata["files"]
                                if entry["path"] not in files
                                and entry["path"].startswith((f"datasets/{prefix}/", f"summary/{prefix}/"))
                                and ".." not in Path(entry["path"]).parts)
                metadata["last_data_change_at"] = now
            metadata["files"] = current_files

        metadata.update(
            status="success", error=None, last_success_at=now, data_changed=bool(added or revised),
            new_rows=added, revised_rows=revised, row_count=len(history),
            first_period=fmt_period(history["period"].min(), config.prd_se),
            latest_period=fmt_period(history["period"].max(), config.prd_se),
            latest_source_missing=source_missing.loc[
                source_missing["period"].eq(history["period"].max()), SERIES_KEYS
            ].to_dict("records"),
        )
        print(f"[OK] {prefix}: {metadata['latest_period']}, new={added}, revised={revised}")
    _write_if_changed(manifest_path, _json_bytes(manifest))
    for path in obsolete:
        path.unlink(missing_ok=True)
    return manifest
