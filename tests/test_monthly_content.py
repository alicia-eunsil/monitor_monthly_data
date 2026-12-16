from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.features.monthly_content import enrich, save_feedback, history_for, validate_issues, track_issues
from src.features.monthly_analysis import build_evidence
from src.features.monthly_report import write_documents


class MonthlyContentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parents[1]/"ai_analysis"
        cls.evidence=build_evidence(cls.root,"2026-10")
        cls.material=enrich(cls.root,cls.evidence)

    def test_seasonality_decomposition_and_source_validation(self):
        facts=self.material["facts"]
        self.assertAlmostEqual(facts["age.1.adjacent"]["value"]-facts["age.1.base_shift"]["value"],
                               facts["age.1.acceleration"]["value"])
        self.assertEqual(self.material["region_count"],17)
        self.assertEqual(len(self.material["charts"]["regions.monthly"]["series"][0]["points"]),18)
        self.assertTrue(all(item["period"]<="2026-10" for item in self.material["rows"]))

    def test_report_round_trip_and_unknown_fact(self):
        issue={"id":"age.1","headline":"청년 고용 둔화","finding":"고용 감소가 이어졌다.","why":"연령별 차이를 보여준다.",
               "interpretation":"원인을 단정하지 않는다.","suitability":"시계열 비교가 적합하다.",
               "facts":["age.1.level","age.1.yoy"],"charts":["age.1.streak_history"]}
        selection={"representative":"age.1","issues":[issue]}
        self.assertEqual(validate_issues(selection,self.material),selection)
        with self.assertRaises(ValueError):
            validate_issues(selection | {"issues":[issue | {"facts":["age.1.level","made.up"]}]},self.material)
        summary=track_issues(selection,self.evidence,self.material,{"2026-09":[issue]}) | {
            "history_periods":["2026-09"],"feedback_count":0}
        self.assertIn("확대",summary["issues"][0]["tracking"])
        with TemporaryDirectory() as directory:
            folder=Path(directory)
            report=write_documents(folder,self.evidence,self.material,summary)
            self.assertTrue(report["passed"])
            self.assertEqual(report["checked_sheets"]["선택차트"],34)
            self.assertIn("-55.6",(folder/"infographic_brief.md").read_text(encoding="utf-8"))
            self.assertFalse(list(folder.glob("*.png")))

    def test_feedback_excludes_future_periods(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            save_feedback(root,"2026-09","장기 추이 비교")
            save_feedback(root,"2026-11","미래 의견")
            self.assertEqual(history_for(root,root,"2026-10")[1],[{"period":"2026-09","text":"장기 추이 비교"}])
