from __future__ import annotations

import json
from pathlib import Path
import re

import streamlit as st

from src.features.infographic_state import file_digest


DOWNLOADS = {
    "monthly_report.md": ("종합 분석보고서", "text/markdown"),
    "key_findings.md": ("주요 인사이트", "text/markdown"),
    "infographic_brief.md": ("ChatGPT 제작 자료", "text/markdown"),
    "chart_data.xlsx": ("차트 데이터", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
}
KPI_IDS = {"T30": "취업자 수", "T90": "고용률", "T80": "실업률", "T60": "경제활동참가율"}


def report_index(root: Path):
    reports = {}
    for file in sorted(root.glob("????-??/*-report-*/validation.json"), reverse=True):
        folder, period = file.parent, file.parent.parent.name
        if period in reports or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", period):
            continue
        try:
            validation = json.loads(file.read_text(encoding="utf-8"))
            if validation.get("passed") is not True or validation.get("period") != period:
                continue
            checksums = validation["files"]
            if not all((folder/name).is_file() and file_digest(folder/name) == checksums[name]
                       for name in (*DOWNLOADS,"analysis.json")):
                continue
            data = json.loads((folder/"analysis.json").read_text(encoding="utf-8"))
            if data.get("period") == period and data.get("region") == "경기도" and data.get("issues"):
                reports[period] = (folder, data)
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return reports


def _value(fact, signed=False):
    unit = fact["unit"]
    digits = 0 if unit in {"개월", "위"} else 2 if unit == "%p" and "격차" in fact["label"] else 1
    return f"{fact['value']:{'+' if signed else ''},.{digits}f}{unit if unit in {'%', '%p'} else ' '+unit}"


def render_monthly_report(root: Path):
    reports = report_index(root)
    st.subheader("경기도 월간 AI 고용 분석")
    if not reports:
        st.caption("아직 공개된 검증 보고서가 없습니다.")
        return
    period = st.selectbox("AI 분석 기준월", list(reports), key="ai_monthly_report_period")
    folder, report = reports[period]
    st.caption(f"{period} · 경기도와 전국 비교 · 아래 기존 요약의 시도·기준월 선택과 별도입니다.")
    for column, (code, label) in zip(st.columns(4), KPI_IDS.items()):
        level, yoy = (report["facts"].get(f"activity.{code}.{suffix}") for suffix in ("level","yoy"))
        if level and yoy:
            column.metric(label, _value(level), f"{_value(yoy, signed=True)} 전년동월 대비", delta_color="off")
    representative = next((issue for issue in report["issues"] if issue["id"] == report["representative"]), None)
    if representative:
        st.markdown("**이달의 대표 분석**")
        st.write(representative["headline"])
        st.write(representative["finding"])
        for fact_id in representative["facts"][:4]:
            fact = report["facts"][fact_id]
            st.text(f"{fact['label']}: {_value(fact, signed=fact['signed'])} ({fact['period']})")
    with st.expander(f"주요 인사이트 {len(report['issues'])}건"):
        for issue in report["issues"]:
            st.write(f"**{issue['headline']}**")
            st.write(issue["finding"])
            st.caption(issue["interpretation"])
    with st.expander("전체 보고서 및 다운로드"):
        display, brief = st.tabs(["종합 분석보고서", "ChatGPT 제작 자료"])
        with display:
            st.markdown((folder/"monthly_report.md").read_text(encoding="utf-8"))
        with brief:
            st.markdown((folder/"infographic_brief.md").read_text(encoding="utf-8"))
        for column, (name, (label, mime)) in zip(st.columns(4), DOWNLOADS.items()):
            column.download_button(label, (folder/name).read_bytes(), file_name=f"{period}_{name}", mime=mime,
                                   key=f"ai_monthly_download_{name}")
