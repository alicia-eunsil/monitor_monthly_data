from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

from src.services import inbox_report as reports


def article(ident,body="통계청 경제활동인구조사 11월 동향 12월 발표"):
    return dict(id=ident,title=f"기사 {ident}",url=f"https://example.org/{ident}",scope="article" if body else "link",
                saved="2026-12-30",body=body,notes=["개인 메모"])


def source():
    return dict(dataset="경제활동인구조사",agency="통계청",indicator="고용률",period="11월",region="",
                purpose="고용 변화",release_title="11월 동향",release_date="12월",source_url="",evidence="통계청 경제활동인구조사")


class ReportTests(unittest.TestCase):
    def test_inbox_lists_articles_and_filters_without_loading_details(self):
        from streamlit.testing.v1 import AppTest

        rows=[article(1)|{"saved":"2026-12-29T16:00:00Z"},
              article(2)|{"saved":"2026-12-30T16:00:00Z"}]
        with patch("src.features.research_view.setting",return_value="test"),patch(
                "src.features.research_view.Inbox") as factory,patch("src.features.research_view.render_collection"):
            inbox=factory.return_value
            inbox.articles.return_value=rows
            app=AppTest.from_string("from src.features.research_view import render_research\nrender_research()").run()
            self.assertFalse(app.exception)
            table=app.dataframe[0].value
            self.assertEqual(list(table.columns),["수집일","기사 제목","바로가기"])
            self.assertEqual(table["기사 제목"].tolist(),["기사 2","기사 1"])
            self.assertEqual(str(table["수집일"][0]),"2026-12-31")
            app.text_input[0].input("org/1").run()
            self.assertEqual(app.dataframe[0].value["바로가기"].tolist(),[rows[0]["url"]])
            app.text_input[0].input("없는 기사").run()
            self.assertFalse(app.dataframe)
            inbox.state.assert_not_called()

    def test_next_step_matches_collection_status(self):
        from streamlit.testing.v1 import AppTest

        rows=[article(1)]
        key=reports.snapshot(rows)[1]
        code="from src.features.collection_view import render_collection\nrender_collection(None,"+ascii(rows)+",'write','password')"
        with patch("src.features.collection_view.jobs",return_value=[]) as jobs:
            app=AppTest.from_string(code).run()
            self.assertIn("② 종합 보고서 요청 (담당자)",[item.label for item in app.expander])
            jobs.return_value=[{"id":2,"snapshot":key,"status":"pending"}]
            app.run()
            self.assertIn("내 연구실 분석",app.info[0].value)
            self.assertFalse(app.checkbox)
            self.assertFalse(app.exception)

    def test_research_heading_visible_without_connection(self):
        from streamlit.testing.v1 import AppTest

        code="from src.features.research_view import render_research\nrender_research()"
        for token in ("","test"):
            with self.subTest(configured=bool(token)),patch("src.features.research_view.setting",return_value=token),patch(
                    "src.features.research_view.Inbox",side_effect=RuntimeError("offline")):
                app=AppTest.from_string(code).run(timeout=30)
                self.assertFalse(app.exception)
                self.assertIn("수집함 전체 분석",[item.value for item in app.subheader])
                self.assertTrue(app.error if token else app.info)

    def test_distinguish_article_counts_releases_and_unknowns(self):
        detail=source()
        groups=reports.inventory([{"id":1,"sources":[detail,detail]},
                                  {"id":2,"sources":[detail,detail|{"dataset":"","release_date":""}]}])
        self.assertEqual(groups[0]["articles"],{1,2})
        self.assertEqual(len(groups[0]["releases"]),1)
        self.assertEqual(groups[1]["name"],reports.UNKNOWN)
        self.assertFalse(groups[1]["releases"])

    def test_full_workflow_snapshot_excludes_notes_links_and_later_captures(self):
        inbox=Mock()
        inbox.pages.return_value=[]
        rows=[article(1),article(2),article(3,"")]
        self.assertTrue(reports.request_report(inbox,rows))
        job=reports.unpack(inbox.request.call_args.kwargs["json"]["body"])|{"id":4}
        self.assertEqual((job["included"],job["excluded"]),(2,1))
        inbox.articles.return_value=rows+[article(5)]
        ai=Mock()
        finding={"text":"동일한 발표를 인용한다.","articles":[1,2]}
        def response(spec,prompt,data):
            self.assertNotIn("개인 메모",str(data))
            if spec==reports.EXTRACT:
                self.assertIn(data["id"],(1,2))
                return {"finding":"고용 변화","limitation":"발췌문","sources":[source()]}
            return {"trends":[finding],"limits":[],"next_questions":[]}
        ai.request.side_effect=response
        with TemporaryDirectory() as directory,patch.object(reports,"jobs",return_value=[job]):
            self.assertTrue(reports.process(inbox,Path(directory),lambda:ai))
            self.assertTrue(reports.process(inbox,Path(directory),lambda:ai))
            self.assertEqual(ai.request.call_count,3)
            self.assertFalse(reports.request_report(inbox,rows))
        result=reports.unpack(inbox.request.call_args.kwargs["json"]["body"])
        self.assertEqual(result["status"],"complete")

    def test_unknown_evidence_blocked(self):
        ai=Mock()
        ai.request.return_value={"sources":[source()|{"evidence":"존재하지 않는 원문"}]}
        with self.assertRaises(ValueError):
            reports.extract(ai,article(1))
        ai.request.return_value={"sources":[source()|{"dataset":"추측한 조사명"}]}
        self.assertEqual(reports.extract(ai,article(1))["sources"][0]["dataset"],"")
        ai.request.return_value={"trends":[{"text":"잘못된 근거","articles":[99]}],"limits":[],"next_questions":[]}
        with TemporaryDirectory() as directory,self.assertRaises(ValueError):
            reports.synthesize(ai,[{"ids":[1]}],Path(directory))

    def test_changed_content_requires_new_consent(self):
        job={"id":2,"snapshot":reports.snapshot([article(1)])[1],"cutoff":1,"status":"pending"}
        inbox=Mock()
        inbox.articles.return_value=[article(1,"수정된 기사")]
        with patch.object(reports,"jobs",return_value=[job]):
            client=Mock()
            self.assertTrue(reports.process(inbox,"",client))
            client.assert_not_called()
        self.assertEqual(reports.unpack(inbox.request.call_args.kwargs["json"]["body"])["status"],"changed")

    def test_completed_report_renders_data_tab(self):
        from streamlit.testing.v1 import AppTest

        row=article(1)
        job={"id":2,"snapshot":reports.snapshot([row])[1],"status":"complete","included":1,"excluded":0,
             "report":{"trends":[{"text":"수집함 내 관측","articles":[1]}],"limits":[],"next_questions":[]}}
        code="from src.features.collection_view import render_collection\nrender_collection(None, "+ascii([row])+", '', '')"
        with patch("src.features.collection_view.jobs",return_value=[job]),patch(
                "src.features.collection_view.cards_for",return_value={1:row|{"sources":[source()]}}):
            app=AppTest.from_string(code).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual([tab.label for tab in app.tabs],["종합 해석과 근거","주로 활용한 데이터"],str(app))
        self.assertIn("경제활동인구조사 · 인용 기사 1건 · 식별된 발표 1건",[item.label for item in app.expander])

    def test_reader_shows_previews_and_switches_sections(self):
        from streamlit.testing.v1 import AppTest

        detail="첫 번째 발견입니다. 후속 설명은 근거와 함께 읽습니다."
        finding={"text":detail,"articles":[1,1]}
        job={"id":3,"report":{"trends":[finding,finding],"limits":[{"text":"비교 기준이 다릅니다.","articles":[1]}],"next_questions":[]}}
        code="from src.features.collection_view import render_findings\nrender_findings("+ascii(job)+","+ascii({1:article(1)})+")"
        app=AppTest.from_string(code).run()
        self.assertFalse(app.exception)
        self.assertNotIn("후속 설명",app.markdown[0].value)
        self.assertIn(detail,app.expander[0].markdown[0].value)
        self.assertEqual(app.expander[0].label,"01 자세히 보기 · 근거 기사 1건")
        app.radio[0].set_value("해석 시 유의점").run()
        self.assertIn("비교 기준",app.markdown[0].value)
        app.radio[0].set_value("업무 적용·후속 질문").run()
        self.assertFalse(app.expander)
        self.assertTrue(app.caption)
