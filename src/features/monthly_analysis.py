from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

import pandas as pd

from src.features.streak_utils import current_streak_length
from src.services.analysis_summary import add_comparisons
from src.transform import build_stats

MONTHLY = {
    "activity": "주요 고용지표", "age": "연령별 취업자", "industry": "산업별 취업자",
    "occupation": "직종별 취업자", "status": "종사상지위별 취업자",
    "inactive_population": "비경제활동인구",
}
CORE = {"T30": "취업자수", "T90": "고용률", "T80": "실업률", "T60": "경제활동참가율"}
REGION = "경기도"
TOTAL = {"계", "전체", "합계", "총계"}
PARTITIONS = {
    "age": {"10", "20", "30", "40", "50", "60"},
    "industry": {"01", "04", "30"},
    "occupation": {"10", "20", "30", "40", "50", "60", "70", "80", "90"},
    "status": {"05", "30"},
}
LATEST_RELEASE_LAG = {"Q": 2, "H": 2}


def month_stamp(value: str) -> pd.Timestamp:
    if len(value) != 7 or value[4] != "-":
        raise ValueError("기준월은 YYYY-MM 형식이어야 합니다.")
    return pd.Timestamp(value + "-01")


def read_history(root: Path, entry: dict, month: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for item in entry["files"]:
        if item["kind"] != "history":
            continue
        relative = Path(item["path"])
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or relative.parts[:1] != ("datasets",):
            raise ValueError("매니페스트 데이터 경로가 올바르지 않습니다.")
        payload = path.read_bytes()
        if len(payload) != item["bytes"] or sha256(payload).hexdigest() != item["sha256"]:
            raise ValueError(f"데이터 체크섬 불일치: {relative}")
        frame = pd.read_csv(path, keep_default_na=False, dtype={"indicator_code": str, "category_code": str, "region_code": str})
        if len(frame) != item["rows"]:
            raise ValueError(f"데이터 행 수 불일치: {relative}")
        frames.append(frame)
    history = pd.concat(frames, ignore_index=True)
    if len(history) != entry["row_count"]:
        raise ValueError("데이터셋 행 수 불일치")
    history["period"] = pd.to_datetime(history["period"], format="%Y-%m-%d")
    cutoff = month - pd.DateOffset(months=LATEST_RELEASE_LAG.get(entry["frequency"], 0))
    history = history[history["period"].le(cutoff)].copy()
    keys = ["region_name", "indicator_name", "category_name", "period"]
    if history.duplicated(keys).any():
        raise ValueError("중복 관측치")
    if not history.empty:
        history = add_comparisons(history.reset_index(drop=True), entry["frequency"])
    return history


def numeric(value):
    return None if pd.isna(value) else round(float(value), 8)


def display_category(value):
    text = re.sub(r"^[1-9]\s+(?=[가-힣])", "", value.lstrip("*- ")).strip()
    return re.sub(r"(?<=\d)\s+-\s+(?=\d)", "~", text)


def series_details(frame: pd.DataFrame, step: int = 1) -> dict:
    frame = frame.sort_values("period").reset_index(drop=True)
    unit = frame.iloc[-1]["unit"]
    frame = frame[frame["unit"].eq(unit)].reset_index(drop=True)
    dates = pd.date_range(frame["period"].min(), frame["period"].max(), freq=pd.DateOffset(months=step))
    values = frame.set_index("period")["value"].reindex(dates)
    adjacent = values.diff().round(8)
    yearly = (values - values.reindex(dates - pd.DateOffset(years=1)).set_axis(dates)).round(8)
    frame["yoy_abs"] = frame["period"].map(yearly)
    prior = frame["value"] - frame["yoy_abs"]
    frame["yoy_pct"] = frame["yoy_abs"] / prior.where(prior.ne(0)) * 100
    stats = build_stats(frame)
    last = dates[-1]
    moving = values.rolling(12 // step, min_periods=12 // step).mean()
    smooth_change = moving.diff(3 if step == 1 else 1)
    def streak(values):
        return {"up": current_streak_length(values, True), "down": current_streak_length(values, False)}
    def direction(value):
        return None if pd.isna(value) else 1 if value > 0 else -1 if value < 0 else 0
    return {
        "period": last.strftime("%Y-%m"), "first_period": dates[0].strftime("%Y-%m"),
        "unit": unit, "value": numeric(values.iloc[-1]),
        "yoy": numeric(yearly.iloc[-1]), "yoy_pct": numeric(frame.iloc[-1]["yoy_pct"]),
        "adjacent": numeric(adjacent.iloc[-1]), "yoy_streak": streak(yearly), "adjacent_streak": streak(adjacent),
        "yoy_turn": (direction(yearly.iloc[-1]), direction(yearly.shift().iloc[-1])),
        "yoy_acceleration": numeric(yearly.diff().iloc[-1]),
        "moving_mean": numeric(moving.iloc[-1]),
        "annual": [{"label": str(year), "value": numeric(group.mean())}
                   for year, group in values.groupby(values.index.year) if group.count() == 12][-15:],
        "smoothed_direction": direction(smooth_change.iloc[-1]),
        "smoothed_prior_direction": direction(smooth_change.shift(3 if step == 1 else 1).iloc[-1]),
        "extremes": {
            key: (value.strftime("%Y-%m") if pd.notna(value) else None) if key.endswith("_period")
            else bool(value) if "_is_new_" in key else numeric(value)
            for key, value in stats.items() if "_all" in key or "_5y" in key or "_10y" in key
        },
        "trend": [{"label": date.strftime("%y.%m"), "value": numeric(value)}
                  for date, value in yearly.tail(12).items()],
        "level_trend": [{"label": date.strftime("%y.%m"), "value": numeric(value)}
                        for date, value in values.tail(60).items()],
        "record_history": [{"label": date.strftime("%Y.%m"), "value": numeric(value)}
                           for date, value in values.items()],
        "streak_history": [{"label": date.strftime("%y.%m"), "value": numeric(value)}
                           for date, value in yearly.tail(max(12, streak(yearly)["up"], streak(yearly)["down"])).items()],
    }


def build_evidence(root: Path, period: str | None) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("mode") != "all_datasets":
        raise ValueError("정식 데이터 매니페스트가 필요합니다.")
    datasets = manifest["datasets"]
    month = month_stamp(period or datasets["province/activity"]["latest_period"])
    tag = month.strftime("%Y-%m")
    stats, facts, charts, candidates = {}, {}, {}, []
    coverage = {}

    def put_fact(key, label, value, unit, source, observed=tag, comparison=None, signed=False):
        if pd.notna(value):
            facts[key] = dict(label=label, value=numeric(value), unit=unit, dataset=source, period=observed,
                              comparison=comparison, signed=signed)

    def add_chart(key, title, unit, kind, series, source):
        if all(points and all(point["value"] is not None for point in points) for _, points in series):
            charts[key] = dict(title=title, unit=unit, kind=kind, dataset=source, period=tag,
                               series=[dict(name=name, points=points) for name, points in series])

    def candidate(key, label, topic, evidence, graph, signal=None):
        if all(item in facts for item in evidence):
            candidates.append(dict(id=key, label=label, topic=topic, facts=evidence,
                                   charts=[item for item in graph if item in charts], signal=signal))

    year_ago = (month - pd.DateOffset(years=1)).strftime("%Y-%m")
    monthly_frames = {}
    for dataset, label in MONTHLY.items():
        path = "province/" + dataset
        entry = datasets[path]
        if entry["status"] != "success":
            raise ValueError(f"월간 필수 데이터 수집 상태 확인 필요: {path}")
        frame = read_history(root, entry, month)
        if frame.empty or frame["period"].max() != month or not frame["region_name"].eq(REGION).any():
            raise ValueError(f"기준월 자료 부족: {path}")
        monthly_frames[dataset] = frame
        coverage[path] = dict(label=label, period=tag, frequency="M", rows=len(frame), url=entry["source_url"])
        local = frame[frame["region_name"].eq(REGION)]
        stats[dataset] = {}
        for index, ((indicator, category), group) in enumerate(local.groupby(["indicator_name", "category_name"])):
            if group["period"].max() != month:
                continue
            code = group.iloc[-1]["indicator_code"] if dataset == "activity" else str(index)
            key = f"{dataset}.{code}"
            details = series_details(group)
            details.update(indicator=indicator, category=category, category_code=group.iloc[-1]["category_code"])
            stats[dataset][key] = details
            item_label = display_category(category) if category else indicator
            unit = "%p" if details["unit"] in ("%", "％") else details["unit"]
            put_fact(key+".level", item_label, details["value"], details["unit"], path)
            put_fact(key+".yoy", item_label+" 전년동월 대비", details["yoy"], unit, path, comparison=year_ago, signed=True)
            put_fact(key+".adjacent", item_label+" 전월 대비", details["adjacent"], unit, path,
                     comparison=(month-pd.DateOffset(months=1)).strftime("%Y-%m"), signed=True)
            put_fact(key+".acceleration", item_label+" 전년동월 증감폭의 전월 대비 변화",
                     details["yoy_acceleration"], unit, path, signed=True)
            for field, label in (("yoy_streak", "전년동월 대비"), ("adjacent_streak", "전월 대비")):
                for direction, description in (("up", "증가"), ("down", "감소")):
                    count = details[field][direction]
                    if count:
                        put_fact(f"{key}.{field}.{direction}", f"{item_label} {label} 연속 {description}", count, "개월", path)
            add_chart(key+".trend", item_label+" 전년동월 대비 추이", unit, "line",
                      [(REGION, details["trend"])], path)
            add_chart(key+".level_trend", item_label+" 월별 추이 (최근 5년)", details["unit"], "line",
                      [(REGION, details["level_trend"])], path)
            add_chart(key+".record_history", item_label+" 전체 수록 기간 월별 추이", details["unit"], "line",
                      [(REGION, details["record_history"])], path)
            add_chart(key+".streak_history", item_label+" 전년동월 대비 연속 증감 구간", unit, "line",
                      [(REGION, details["streak_history"])], path)
            if len(details["annual"]) > 2:
                add_chart(key+".annual", item_label+" 연평균 추이 (완결 연도)", details["unit"], "line",
                          [(REGION, details["annual"])], path)
            for field, label in (("max", "최고"), ("min", "최저")):
                for window, scope in (("all", "전체"), ("5y", "최근 5년"), ("10y", "최근 10년")):
                    stat = details["extremes"]
                    put_fact(f"{key}.record.{field}.{window}", f"{item_label} {scope} {label}",
                             stat[f"level_{field}_{window}_value"], details["unit"], path,
                             observed=stat[f"level_{field}_{window}_period"])
        if dataset != "activity":
            categories = [(key, val) for key, val in stats[dataset].items()
                          if val["category"] not in TOTAL and val["yoy"] is not None]
            categories.sort(key=lambda item: abs(item[1]["yoy"]), reverse=True)
            featured = categories[:4]
            if dataset == "age":
                featured = list(dict(featured + [(key, value) for key, value in categories
                                                 if value["category_code"] in {"70", "75"}]).items())
            for key, details in featured:
                row = local[(local["period"].eq(month)) & (local["category_name"].eq(details["category"]))].iloc[0]
                label = display_category(details["category"])
                put_fact(key+".share", label+"의 총계 대비 비중", row["share_pct"], "%", path)
                put_fact(key+".share_yoy", label+"의 비중 변화", row["share_yoy_pp"], "%p", path,
                         comparison=year_ago, signed=True)
                related = [key+".level", key+".yoy", *[key+suffix for suffix in (".share", ".share_yoy") if key+suffix in facts]]
                related += [fact_id for fact_id in (key+".adjacent", key+".acceleration") if fact_id in facts]
                candidate(key, details["category"], dataset, related, [key+".trend", key+".annual"], details["yoy"])
            native_codes = PARTITIONS.get(dataset, set())
            latest = local[local["period"].eq(month) & local["category_code"].str.lstrip("0").isin(
                {code.lstrip("0") for code in native_codes})]
            points = [{"label": display_category(row.category_name), "value": numeric(row.yoy_abs)}
                      for row in latest.itertuples() if pd.notna(row.yoy_abs)]
            if len(points) >= 2:
                add_chart(dataset+".bars", MONTHLY[dataset]+" 전년동월 대비", "천명", "bars", [(REGION, points)], path)
                for item in candidates:
                    if item["topic"] == dataset:
                        item["charts"].append(dataset+".bars")
                shares = [{"label": display_category(row.category_name), "value": numeric(row.share_yoy_pp)}
                          for row in latest.itertuples() if pd.notna(row.share_yoy_pp)]
                if len(shares) >= 2:
                    add_chart(dataset+".shares", MONTHLY[dataset]+" 구성비 변화", "%p", "bars", [(REGION, shares)], path)
            for key, details in featured:
                item = next(entry for entry in candidates if entry["id"] == key)
                category = details["category"]
                peers = frame[frame["period"].eq(month) & frame["category_name"].eq(category)]
                nationwide = peers[peers["region_name"].eq("전국")]
                if not nationwide.empty:
                    local_row = peers[peers["region_name"].eq(REGION)].iloc[0]
                    national_row = nationwide.iloc[0]
                    rates = [numeric(local_row["yoy_pct"]), numeric(national_row["yoy_pct"])]
                    if None not in rates and local_row["unit"] == national_row["unit"]:
                        add_chart(key+".comparison", display_category(category)+" 취업자 증감률 지역 비교"
                                  if dataset != "inactive_population" else display_category(category)+" 증감률 지역 비교",
                                  "%", "bars", [("전년동월 대비", [{"label": name, "value": value}
                                                                   for name, value in zip((REGION, "전국"), rates)])], path)
                        put_fact(key+".gap", display_category(category)+" 경기도·전국 증감률 격차",
                                 rates[0]-rates[1], "%p", path, comparison=year_ago, signed=True)
                        item["charts"].append(key+".comparison")
                totals = local[local["period"].eq(month) & local["category_name"].isin(TOTAL)]
                if dataset != "inactive_population" and len(totals) == 1:
                    denominator = totals.iloc[0]["yoy_abs"]
                    if pd.notna(denominator) and denominator != 0:
                        put_fact(key+".contribution", display_category(category)+"의 전체 취업자 순증감 대비 비중",
                                 details["yoy"]/denominator*100, "%", path, comparison=year_ago, signed=True)
                item["charts"] += [dataset+".shares"] if dataset+".shares" in charts else []
                item["facts"] = list(dict.fromkeys(item["facts"] + [fact_id for fact_id in facts if fact_id.startswith(key+".")]))

    main = monthly_frames["activity"]
    path = "province/activity"
    for code, name in CORE.items():
        key = "activity."+code
        details = stats["activity"][key]
        evidence = [key+".level", key+".yoy", *[fact for fact in facts if fact.startswith(key+".yoy_streak")
                    or fact in {key+".adjacent", key+".acceleration"}]]
        candidate(key, name+"의 변화", "activity", evidence, [key+".trend", key+".annual"], details["yoy"])
    employment = main[main["indicator_code"].eq("T30")]
    geography = employment[employment["period"].eq(month)]
    local = geography[geography["region_name"].eq(REGION)].iloc[0]
    national = geography[geography["region_name"].eq("전국")].iloc[0]
    comparable = geography[~geography["region_name"].isin(["전국", "전남광주통합특별시"])].dropna(subset=["yoy_pct"])
    rank = int(comparable["yoy_pct"].gt(local["yoy_pct"]).sum()+1)
    put_fact("regions.national_yoy", "전국 취업자 전년동월 대비", national["yoy_abs"], "천명", path, comparison=year_ago, signed=True)
    put_fact("regions.gap", "경기도와 전국 취업자 증감률 격차", local["yoy_pct"]-national["yoy_pct"], "%p", path, comparison=year_ago, signed=True)
    put_fact("regions.rank", "시도 취업자 증감률 순위", rank, "위", path)
    if pd.notna(national["yoy_abs"]) and national["yoy_abs"] != 0:
        put_fact("regions.contribution", "전국 취업자 순증감 중 경기도 비중", local["yoy_abs"]/national["yoy_abs"]*100, "%", path)
    points = [(name, [{"label": row.period.strftime("%y.%m"), "value": numeric(row.yoy_pct)}
                     for row in group.sort_values("period").tail(12).itertuples()])
              for name, group in employment[employment["region_name"].isin(["전국", REGION])].groupby("region_name")]
    add_chart("regions.trend", "전국과 경기도 취업자 전년동월 증감률", "%", "line", points, path)
    candidate("regions.relative", "전국과 경기도의 고용 변화", "regions",
              ["activity.T30.yoy", "regions.national_yoy", "regions.gap", "regions.rank",
               *(["regions.contribution"] if "regions.contribution" in facts else [])], ["regions.trend"], facts.get("regions.gap", {}).get("value"))
    pairs = [("T30", "T90"), ("T80", "T60")]
    for left, right in pairs:
        first, second = stats["activity"]["activity."+left], stats["activity"]["activity."+right]
        if first["yoy"] is not None and second["yoy"] is not None:
            extra = [f"activity.{code}.yoy" for code in (("T10",) if left == "T30" else ("T20", "T40"))]
            candidate(f"activity.{left}.{right}", first["indicator"]+"와 "+second["indicator"]+"의 동행 여부", "activity",
                      [f"activity.{left}.yoy", f"activity.{right}.yoy", *[key for key in extra if key in facts]],
                      [f"activity.{left}.trend", f"activity.{right}.trend"],
                      [first["yoy"], second["yoy"]])

    auxiliary = {}
    for item in candidates:
        level_trend = item["id"]+".level_trend"
        if level_trend in charts:
            item["charts"].append(level_trend)
        if item["topic"] in {"activity", "regions", "inactive_population"}:
            item["charts"] = list(dict.fromkeys(item["charts"] + (["regions.trend"] if "regions.trend" in charts else [])))
        item["charts"] = list(dict.fromkeys(item["charts"]))
        if item["id"] == "regions.relative" and "activity.T30.annual" in charts:
            item["charts"].append("activity.T30.annual")
        if item["topic"] == "age":
            item["context"] = "연령 세부·합계 구간은 일부 겹칩니다. 연령별 순증감 비중은 선택한 구간의 값입니다."
    for key, entry in datasets.items():
        if key in coverage or entry["status"] != "success":
            continue
        frame = read_history(root, entry, month)
        if frame.empty:
            continue
        latest = frame["period"].max()
        subset = frame[frame["period"].eq(latest) & frame["region_name"].eq(REGION)]
        coverage[key] = dict(label=entry["title"], period=latest.strftime("%Y-%m"), frequency=entry["frequency"],
                             rows=len(frame), url=entry["source_url"])
        records = subset[["indicator_name", "category_name", "unit", "value", "yoy_abs"]].to_dict("records")
        auxiliary[key] = {"period": latest.strftime("%Y-%m"), "frequency": entry["frequency"],
                          "records": [{k: numeric(v) if k in {"value", "yoy_abs"} else v
                                       for k, v in row.items()} for row in records]}
    return dict(period=tag, region=REGION, coverage=coverage, stats=stats, facts=facts, charts=charts,
                candidates=candidates, auxiliary=auxiliary, geography=comparable[["region_name", "yoy_pct"]].to_dict("records"))
