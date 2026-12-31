from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest


class WorkspaceRoutingTests(TestCase):
    def test_login_and_research_do_not_load_employment_data(self):
        path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(path), default_timeout=30)
        app.secrets["access_code"] = "test-access"
        app.secrets["api_key"] = "test-kosis"
        with patch("src.services.loader.load_data_with_local_cache", side_effect=lambda **kwargs: st.stop()) as loader, \
             patch("src.features.research_view.render_research") as research:
            app.run()
            self.assertFalse(app.radio)
            app.text_input(key="_access_code_input").input("test-access")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIsNone(app.radio(key="active_workspace").value)
            self.assertTrue(any("Working Space</h2>" in item.value for item in app.markdown))
            loader.assert_not_called()
            research.assert_not_called()

            app.radio(key="active_workspace").set_value("리서치 노트").run()
            self.assertFalse(any("Working Space</h2>" in item.value for item in app.markdown))
            self.assertIn("리서치 노트",app.columns[0].markdown[0].value)
            self.assertEqual(app.columns[1].radio[0].key,"active_workspace")
            self.assertEqual(app.radio(key="active_workspace").value,"리서치 노트")
            app.run()
            self.assertFalse(app.exception)
            research.assert_called()
            loader.assert_not_called()

            app.radio(key="active_workspace").set_value("경제활동인구 모니터링").run()
            self.assertFalse(app.exception)
            loader.assert_called_once()
            self.assertIn("경제활동인구 모니터링",app.columns[0].markdown[0].value)
            self.assertIn("Commit:",app.columns[0].markdown[0].value)
            app.radio(key="active_workspace").set_value("리서치 노트").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.radio(key="active_workspace").value,"리서치 노트")
            loader.assert_called_once()
