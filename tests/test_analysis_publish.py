from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from scripts.collect_api import load_kosis_key
from src.config import GYEONGGI_SIGUNGU, TARGET_REGIONS
from src.features.insights import compute_rate_factor_decomposition
from src.kosis_client import KosisClient
from src.services.analysis_publish import _file_parts, configured_datasets, publish
from src.services.analysis_summary import add_comparisons, build_summary
from src.transform import add_yoy, build_stats, normalize_records

MONTHLY_ITEMS = {
    "T10": ("15세이상인구", 100), "T20": ("경제활동인구", 70), "T30": ("취업자", 64),
    "T40": ("실업자", 6), "T50": ("비경제활동인구", 30), "T60": ("경제활동참가율", 70),
    "T80": ("실업률", 8), "T90": ("고용률", 64), "T100": ("15~64세 고용률", 70),
}
MONTHLY_CONFIG = configured_datasets(pilot=True)[0][1]


def monthly_records(first: str, last: str) -> list[dict]:
    records = []
    for index, period in enumerate(pd.period_range(first, last, freq="M")):
        for code, (name, value) in MONTHLY_ITEMS.items():
            records.append({
                "C1_OBJ_NM": "경기도", "C1": "31", "ITM_ID": code, "ITM_NM": name,
                "UNIT_NM": "%" if name.endswith(("률", "율")) else "천명",
                "PRD_DE": period.strftime("%Y%m"), "DT": str(value + index / 10),
            })
    return records


class AnalysisPublishTests(unittest.TestCase):
    def test_live_api_dimension_and_unit_labels(self):
        config = next(config for scope, config in configured_datasets() if scope == "province" and config.key == "age")
        base = {"PRD_DE": "202610", "ITM_ID": "T30", "ITM_NM": "취업자", "UNIT_NM": "천명",
                "C1_OBJ_NM": "시도별", "C2_OBJ_NM": "연령별"}
        observations = [
            {**base, "C1": "35", "C1_NM": "전북특별자치도", "C2": "00", "C2_NM": "계", "DT": "70"},
            {**base, "C1": "35", "C1_NM": "전북특별자치도", "C2": "10", "C2_NM": "15~19세", "DT": "8"},
            {**base, "C1": "12", "C1_NM": "전남광주통합특별시", "C2": "00", "C2_NM": "계", "DT": "90"},
        ]
        frame = normalize_records(config, observations, reject_conflicting_duplicates=True)
        self.assertEqual(set(zip(frame["region_name"], frame["category_name"])),
                         {("전라북도", "계"), ("전라북도", "15~19세"), ("전남광주통합특별시", "계")})
        _, config = next((scope, config) for scope, config in configured_datasets()
                         if scope == "gyeonggi31" and config.key == "age")
        rate = {**base, "PRD_DE": "202601", "C1": "3101", "C1_NM": "수원시", "C2": "00", "C2_NM": "계",
                "ITM_ID": "T12", "ITM_NM": "고용률 (%)", "DT": "61"}
        frame = normalize_records(config, [rate], "gyeonggi31", reject_conflicting_duplicates=True)
        self.assertEqual((frame.iloc[0]["indicator_name"], frame.iloc[0]["unit"]), ("고용률", "%"))

    def test_monthly_pilot_update_lifecycle(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            for folder in ("reports", "feedback"):
                (root / folder).mkdir()
                (root / folder / "note.md").write_text("keep", encoding="utf-8")
            records = monthly_records("2023-01", "2026-02")
            latest = "202601"

            def fetch(config, end):
                return [record for record in records if config.start_prd_de <= record["PRD_DE"] <= min(end, latest)]

            def run(source=fetch):
                manifest = publish(root, source, pilot=True, end_period=lambda _: "202602")
                return manifest["datasets"]["province/activity"]

            def file_state(metadata):
                return {
                    entry["path"]: ((root / entry["path"]).read_bytes(), (root / entry["path"]).stat().st_mtime_ns)
                    for entry in metadata["files"]
                }

            config = replace(MONTHLY_CONFIG, start_prd_de="202301")
            with patch("src.services.analysis_publish.configured_datasets", return_value=[("province", config)]):
                first = run()
                self.assertEqual(first["status"], "success", first.get("error"))
                self.assertEqual(first["row_count"], 37 * 9)
                latest_csv = pd.read_csv(root / "datasets/province/activity/latest.csv", dtype={"region_code": str})
                self.assertEqual(set(latest_csv["region_code"]), {"31"})
                all_files = file_state(first)
                unchanged = run()
                self.assertFalse(unchanged["data_changed"])
                self.assertEqual(file_state(unchanged), all_files)

                summary = json.loads((root / "summary/province/activity/latest.json").read_text(encoding="utf-8"))
                histories = [root / entry["path"] for entry in first["files"] if entry["kind"] == "history"]
                history = pd.concat([pd.read_csv(path, keep_default_na=False, parse_dates=["period"]) for path in histories])
                app_stats = build_stats(add_yoy(history[history["indicator_code"].eq("T30")]).reset_index(drop=True))
                employment = next(series for series in summary["series"] if series["indicator_name"] == "취업자")
                self.assertAlmostEqual(employment["value"], app_stats["latest_value"])
                self.assertAlmostEqual(employment["yoy_abs"], app_stats["yoy_abs_latest_value"])
                self.assertAlmostEqual(employment["extremes"]["level_min_5y_value"], app_stats["level_min_5y_value"])
                self.assertAlmostEqual(employment["changes"]["3m"]["absolute"], 0.3)
                self.assertEqual(employment["rising_periods"], 36)
                trend_path = root / "summary/province/activity/gyeonggi_annual_trend.json"
                trend = json.loads(trend_path.read_text(encoding="utf-8"))
                trend_employment = next(series for series in trend["series"] if series["indicator"] == "취업자")
                self.assertTrue(trend_employment["years"][-2]["full_year"])
                self.assertFalse(trend_employment["years"][-1]["full_year"])
                self.assertEqual(trend_employment["years"][-1]["months"], [1])
                self.assertAlmostEqual(trend_employment["years"][-1]["mean_change_vs_same_months_last_year"], 1.2)

                january = next(record for record in records if record["PRD_DE"] == "202601" and record["ITM_ID"] == "T30")
                january["DT"] = "71.5"
                revised = run()
                self.assertEqual((revised["new_rows"], revised["revised_rows"]), (0, 1))
                self.assertEqual(revised["latest_period"], "2026-01")
                self.assertEqual(file_state(revised)["datasets/province/activity/history/2023.csv"],
                                 all_files["datasets/province/activity/history/2023.csv"])
                latest = "202602"
                added = run()
                self.assertEqual((added["new_rows"], added["revised_rows"]), (9, 0))
                self.assertEqual(added["row_count"], first["row_count"] + 9)
                after_addition = file_state(added)

                def failed(*args):
                    raise RuntimeError("https://example.test/?apiKey=secret_test_value")

                failure = run(failed)
                self.assertEqual((failure["status"], failure["data_changed"]), ("failed", None))
                self.assertEqual(failure["last_success_at"], added["last_success_at"])
                self.assertEqual(file_state(failure), after_addition)
                self.assertNotIn("secret_test_value", (root / "manifest.json").read_text(encoding="utf-8"))
                missing = run(lambda *args: [row for row in fetch(*args) if row["PRD_DE"] != "202506"])
                self.assertEqual(missing["error"], "missing_or_invalid_periods")
                missing_item = run(lambda *args: [row for row in fetch(*args) if row is not january])
                self.assertEqual(missing_item["error"], "missing_existing_observations")
                duplicate = run(lambda *args: fetch(*args) + [{**january, "DT": "72.5"}])
                self.assertEqual(duplicate["error"], "conflicting_duplicate_observations")
                invalid_unit = run(lambda *args: [
                    {**record, "UNIT_NM": "%"} if record is january else record for record in fetch(*args)
                ])
                self.assertEqual(invalid_unit["error"], "unexpected_unit_or_value_range")
                self.assertEqual(file_state(duplicate), after_addition)
                for folder in ("reports", "feedback"):
                    self.assertEqual((root / folder / "note.md").read_text(), "keep")

    def test_first_failure_has_no_data_files(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            entry = publish(root, lambda *_: [], pilot=True)["datasets"]["province/activity"]
            self.assertEqual(entry["status"], "failed")
            self.assertEqual(entry["files"], [])
            self.assertIsNone(entry["last_success_at"])
            self.assertFalse((root / "datasets").exists())

    def test_source_dash_is_distinct_from_absent_row(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            config = replace(MONTHLY_CONFIG, key="age", itm_id="T30+", start_prd_de="202410", has_category=True)
            records = [
                {**row, "C2_NM": "계", "C2": "00"} for row in monthly_records("2024-10", "2025-10")
                if row["ITM_ID"] == "T30"
            ]
            records.extend(
                {**row, "C2_NM": "15~19세", "C2": "10", "DT": "-" if row["PRD_DE"] == "202510" else "10"}
                for row in list(records)
            )
            with patch("src.services.analysis_publish.configured_datasets", return_value=[("province", config)]):
                entry = publish(root, lambda *_: records, pilot=True,
                                end_period=lambda _: "202510")["datasets"]["province/age"]
            self.assertEqual(entry["status"], "success", entry.get("error"))
            self.assertEqual(entry["row_count"], 25)
            self.assertEqual(entry["latest_source_missing"], [
                {"region_name": "경기도", "indicator_name": "취업자", "category_name": "15~19세"},
            ])

    def test_configuration_and_partition(self):
        configs = configured_datasets()
        self.assertEqual(len({(scope, config.key) for scope, config in configs}), 12)
        self.assertEqual({config.prd_se for _, config in configs}, {"M", "Q", "H"})
        frame = pd.DataFrame({"region_name": ["경기도", "서울특별시"], "value": [100, 200]})
        parts = {}
        with patch("src.services.analysis_publish.MAX_FILE_BYTES", 48):
            _file_parts(frame, "history/2026", "history", parts)
        self.assertEqual(len(parts), 2)
        self.assertTrue(all(len(part[2]) <= 48 for part in parts.values()))

    def test_all_dataset_paths_and_frequencies(self):
        codes = {"M": ("202501", "202601", "MS"), "Q": ("202501", "202601", "QS"),
                 "H": ("202501", "202601", "2QS")}
        scopes_by_table = {config.tbl_id: scope for scope, config in configured_datasets()}
        datasets = [(scope, replace(config, start_prd_de="202501")) for scope, config in configured_datasets()]

        def fetch(config, end):
            scope = scopes_by_table[config.tbl_id]
            regions = GYEONGGI_SIGUNGU if scope == "gyeonggi31" else TARGET_REGIONS
            frequency = config.prd_se
            periods = pd.date_range("2025-01-01", "2026-01-01", freq=codes[frequency][2])
            return [
                {
                    "C1_OBJ_NM": region, "ITM_ID": item,
                    "ITM_NM": MONTHLY_ITEMS.get(item, (item,))[0] if frequency == "M" else item,
                    "C2_OBJ_NM": "계", "C3_OBJ_NM": "계",
                    "UNIT_NM": "%" if config.key == "activity" and item in (
                        {"T60", "T80", "T90", "T100"} if frequency == "M"
                        else {"T6", "T7", "T8", "T9", "T10", "T11"}
                    ) else "천명",
                    "PRD_DE": f"{period.year}{(period.month - 1) // {'M': 1, 'Q': 3, 'H': 6}[frequency] + 1:02d}",
                    "DT": "50",
                }
                for period in periods for region in regions for item in config.itm_id.strip("+").split("+")
            ]

        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            with patch("src.services.analysis_publish.configured_datasets", return_value=datasets):
                manifest = publish(Path(directory), fetch, end_period=lambda frequency: codes[frequency][1])
            self.assertEqual(len(manifest["datasets"]), 12)
            for key, entry in manifest["datasets"].items():
                self.assertEqual(entry["status"], "success", (key, entry["error"]))
                self.assertTrue((Path(directory) / f"summary/{key}/latest.json").is_file())

    def test_halfyear_outbound_code(self):
        config = next(config for scope, config in configured_datasets() if scope == "gyeonggi31")
        client = KosisClient(api_key="test", halfyear_api_code="S")
        with patch.object(client._session, "get") as get:
            get.return_value.json.return_value = [{"DT": "100", "PRD_DE": "202601", "ITM_ID": "T1",
                                                  "C1_OBJ_NM": "수원시"}]
            client.fetch(replace(config, start_prd_de="202601"), "202601")
            self.assertEqual(get.call_args.kwargs["params"]["prdSe"], "S")
            self.assertEqual(config.prd_se, "H")

    def test_key_sources(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            project = Path(directory)
            home = project / "home"
            self.assertEqual(load_kosis_key(project, home), "")
            (project / ".env").write_text("KOSIS_API_KEY='fixture-env-file'\n", encoding="utf-8")
            self.assertEqual(load_kosis_key(project, home), "fixture-env-file")
            os.environ["KOSIS_API_KEY"] = "fixture-environment"
            self.assertEqual(load_kosis_key(project, home), "fixture-environment")
            (home / ".streamlit").mkdir(parents=True)
            (home / ".streamlit/secrets.toml").write_text('api_key = "fixture-user"\n', encoding="utf-8")
            self.assertEqual(load_kosis_key(project, home), "fixture-user")
            (project / ".streamlit").mkdir()
            (project / ".streamlit/secrets.toml").write_text('api_key = "fixture-project"\n', encoding="utf-8")
            self.assertEqual(load_kosis_key(project, home), "fixture-project")

    def test_period_alignment_and_shares(self):
        rows = []
        for period, total in [("2025-03-01", 100), ("2025-12-01", 115), ("2026-03-01", 120)]:
            for category, value in [("계", total), ("청년", 30)]:
                rows.append({"region_name": "경기도", "indicator_name": "취업자", "category_name": category,
                             "period": pd.Timestamp(period), "unit": "천명", "value": float(value)})
        result = add_comparisons(pd.DataFrame(rows), "Q")
        youth = result[result["category_name"].eq("청년")].iloc[-1]
        self.assertEqual(youth["share_pct"], 25)
        self.assertEqual(youth["share_yoy_pp"], -5)
        self.assertEqual(youth["change_3m"], 0)
        self.assertTrue(pd.isna(youth["change_6m"]))
        monthly = add_comparisons(pd.DataFrame(rows), "M")
        self.assertTrue(pd.isna(monthly.iloc[-1]["change_6m"]))

    def test_halfyear_decomposition_matches_app(self):
        indicators = [
            ("T1", "15세이상인구", 900, 890), ("T2", "경제활동인구", 711.3, 696.8),
            ("T3", "취업자", 689.2, 672.4), ("T4", "실업자", 22.1, 24.4),
            ("T7", "고용률", 76.6, 75.6), ("T8", "실업률", 3.1, 3.5),
        ]
        records = []
        for code, indicator, previous, current in indicators:
            for period, value in [("2025-06-01", previous), ("2026-06-01", current)]:
                records.append({
                    "dataset_key": "activity", "dataset_title": "경제활동인구현황", "prd_se": "H",
                    "region_name": "수원시", "indicator_name": indicator, "indicator_code": code,
                    "category_name": "", "unit": "%" if indicator.endswith("률") else "천명",
                    "period": pd.Timestamp(period), "value": value,
                })
        frame = pd.DataFrame(records)
        enriched = add_comparisons(frame, "H")
        self.assertNotIn("change_3m", enriched)
        exported = build_summary(enriched, "H", "activity")
        existing, metadata = compute_rate_factor_decomposition(frame, "수원시")
        self.assertTrue(metadata["ok"])
        self.assertEqual(exported["year_ago_period"], "2025-상반기")
        self.assertEqual(exported["rate_factor_decomposition"],
                         [{"region_name": "수원시", **record} for record in existing.to_dict("records")])
