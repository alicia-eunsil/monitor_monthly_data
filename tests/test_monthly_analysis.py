from decimal import Decimal
import csv
from pathlib import Path
import unittest

import pandas as pd

from src.features.monthly_analysis import CORE, build_evidence, series_details

ROOT = Path(__file__).resolve().parents[1] / "ai_analysis"


class MonthlyAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = {}
        for path in sorted((ROOT/"datasets/province/activity/history").rglob("*.csv")):
            with path.open(encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    if row["region_code"] == "31" and row["indicator_code"] in CORE:
                        cls.history.setdefault(row["indicator_code"], {})[pd.Timestamp(row["period"])] = Decimal(row["value"])

    def test_three_historical_runs_against_original_csv(self):
        for month in ("2026-08", "2026-09", "2026-10"):
            with self.subTest(month=month):
                evidence = build_evidence(ROOT, month)
                current = pd.Timestamp(month+"-01")
                self.assertEqual(len(evidence["coverage"]), 12)
                self.assertTrue(all(item["period"] <= month for item in evidence["coverage"].values()))
                self.assertTrue(all(point["label"] <= current.strftime("%Y.%m" if len(point["label"]) == 7 else "%y.%m")
                                    for chart in evidence["charts"].values() for series in chart["series"]
                                    for point in series["points"] if chart["kind"] == "line" and "." in point["label"]))
                for code in CORE:
                    values = self.history[code]
                    key = "activity."+code
                    stats = evidence["stats"]["activity"][key]
                    self.assertEqual(stats["value"], float(values[current]))
                    self.assertEqual(stats["yoy"], float(values[current]-values[current-pd.DateOffset(years=1)]))
                    for months, field in ((12,"yoy_streak"),(1,"adjacent_streak")):
                        cursor = current
                        signs = []
                        while cursor in values and (start := cursor-pd.DateOffset(months=months)) in values:
                            diff = values[cursor]-values[start]
                            signs.append(1 if diff > 0 else -1 if diff < 0 else 0)
                            cursor -= pd.DateOffset(months=1)
                        for sign, label in ((1,"up"),(-1,"down")):
                            expected = next((index for index,value in enumerate(signs) if value != sign),len(signs))
                            self.assertEqual(stats[field][label],expected,(month,code,field))
                    for label, years in (("all",100),("5y",5),("10y",10)):
                        dated = {date:value for date,value in values.items() if current-pd.DateOffset(years=years)<=date<=current}
                        for extreme, operation in (("max",max),("min",min)):
                            target = operation(dated.values())
                            self.assertEqual(stats["extremes"][f"level_{extreme}_{label}_value"],float(target))
                            self.assertEqual(stats["extremes"][f"level_{extreme}_{label}_period"],
                                             min(date for date,val in dated.items() if val==target).strftime("%Y-%m"))

    def test_gap_breaks_both_streaks(self):
        frame = pd.DataFrame({"period":pd.to_datetime(["2025-01-01","2025-02-01","2026-01-01","2026-03-01"]),
                              "value":[10,11,20,21],"unit":"천명"})
        result = series_details(frame)
        self.assertEqual(result["adjacent_streak"],{"up":0,"down":0})
        self.assertEqual(result["yoy_streak"],{"up":0,"down":0})
