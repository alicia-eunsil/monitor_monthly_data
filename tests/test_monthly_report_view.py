from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from streamlit.testing.v1 import AppTest

from src.features.infographic_state import file_digest, save_json
from src.features.monthly_report_view import DOWNLOADS, report_index


ROOT = Path(__file__).resolve().parents[1] / "ai_analysis" / "reports" / "monthly"


class MonthlyReportViewTests(unittest.TestCase):
    def test_summary_renders_published_report(self):
        app = AppTest.from_string(
            "from pathlib import Path\n"
            "from src.features.monthly_report_view import render_monthly_report\n"
            f"render_monthly_report(Path({str(ROOT)!r}))"
        ).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[0].value,"2026-10")
        self.assertEqual(len(app.metric),4)
        self.assertEqual(len(app.get("download_button")),4)
        self.assertTrue(any("수록 기간 최저" in item.value for item in app.markdown))

    def test_corrupt_and_unfinished_reports_are_not_shown(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            completed=root/"2026-10"/"sample-report-test"
            completed.mkdir(parents=True)
            for name in DOWNLOADS:
                (completed/name).write_bytes(b"sample")
            save_json(completed/"analysis.json",{"period":"2026-10","region":"경기도","issues":[{"id":"test"}]})
            checksums={name:file_digest(completed/name) for name in (*DOWNLOADS,"analysis.json")}
            save_json(completed/"validation.json",{"period":"2026-10","passed":True,"files":checksums})
            self.assertIn("2026-10",report_index(root))
            (completed/"chart_data.xlsx").write_bytes(b"corrupt")
            self.assertEqual(report_index(root),{})
            app=AppTest.from_string(
                "from pathlib import Path\n"
                "from src.features.monthly_report_view import render_monthly_report\n"
                f"render_monthly_report(Path({str(root)!r}))"
            ).run()
            self.assertFalse(app.exception)
            self.assertIn("아직 공개된",app.caption[0].value)
