import hmac
import os

import requests
import streamlit as st

from src.services.github_inbox import Inbox, related
from src.features.collection_view import render_collection


def setting(name):
    if os.getenv(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name,""))
    except (FileNotFoundError,KeyError):
        return ""


def render_research():
    st.title("리서치 노트")
    st.subheader("수집함 전체 분석")
    st.markdown("① 크롬 핀으로 기사 저장 → ② 웹에서 종합 보고서 요청 → ③ PC에서 작업자 실행 → ④ 웹에서 결과 확인")
    token=setting("RESEARCH_READ_TOKEN")
    if not token:
        st.info("아직 웹 수집함을 연결하지 않았습니다. 앱 관리자가 Streamlit Secrets에 RESEARCH_READ_TOKEN을 설정해야 합니다.")
        return
    try:
        inbox=Inbox(token)
        rows=inbox.articles()
        try:
            render_collection(inbox,rows,setting("RESEARCH_OWNER_TOKEN"),setting("RESEARCH_OWNER_PASSWORD"))
        except (RuntimeError,ValueError,requests.RequestException):
            st.warning("전체 분석 요청 또는 보고서를 불러오지 못했습니다. GitHub 연결과 수집함 접근 권한을 확인한 뒤 다시 시도하세요.")
        with st.container(border=True):
            st.subheader("기사 수집함")
            st.caption("빨간 핀으로 저장한 기사 목록입니다. 한 편을 선택하면 그 기사의 원문과 분석 상태를 볼 수 있습니다.")
            query=st.text_input("기사 제목·주소 검색").strip().casefold()
            index={item["id"]:item for item in rows if query in (item["title"]+" "+item["url"]).casefold()}
            if not index:
                st.info("검색 결과가 없습니다." if query else "아직 저장된 기사가 없습니다.")
                return
            ident=st.selectbox("읽을 기사 선택",list(index),format_func=lambda key:index[key]["title"])
            row=index[ident]
            state=inbox.state(row)
            st.link_button("선택한 기사 원문 열기",row["url"])
            status="개별 분석 완료" if state["result"] else "링크만 저장" if not row["body"] else "개별 분석 허용" if state["allowed"] else "개별 분석 미허용"
            st.caption(f"{row['saved']} · {status}")
        if state["result"]:
            st.subheader("선택한 기사의 AI 분석")
            result=state["result"]
            for key,label in (("summary","핵심 내용"),("statistics","통계 수치"),("attributed_sources","기사 인용 출처 · 미검증"),
                              ("significance","시사점"),("application","업무 적용")):
                st.markdown(f"**{label}**")
                value=result[key]
                st.text("\n".join(value) if isinstance(value,list) else value)
            for item in result["connections"]:
                st.text(item["comparison"])
                source=next((entry for entry in rows if entry["id"]==item["id"]),None)
                if source:
                    st.link_button(f"분석 근거 #{source['id']}",source["url"])
        with st.container(border=True):
            st.subheader("함께 읽을 과거 기사")
            st.caption("지금 고른 기사보다 먼저 저장한 기사 중, 제목과 본문 앞부분에서 같은 단어가 많이 나온 순으로 최대 3편을 보여줍니다. 웹에서 새로 검색한 결과는 아닙니다.")
            matches=related(rows,row)[:3]
            if not matches:
                st.info("먼저 저장한 기사 중 겹치는 단어가 있는 기사가 아직 없습니다.")
            for other in matches:
                st.link_button(f"원문 열기 · {other['title']}",other["url"])
        password=setting("RESEARCH_OWNER_PASSWORD")
        write=setting("RESEARCH_OWNER_TOKEN")
        if password and write:
            with st.expander("선택 기능 · 기사 한 편 분석 및 개인 메모 (담당자)"):
                st.caption("지금 선택한 기사 한 편만 따로 분석하거나 메모할 때 사용하세요. 종합 보고서를 만들 때는 이곳에서 허용할 필요가 없습니다.")
                entered=st.text_input("담당자 비밀번호",type="password")
                if not entered or not hmac.compare_digest(entered.encode(),password.encode()):
                    return
                if row["body"] and st.button("이 기사만 분석 허용 취소" if state["allowed"] else "이 기사만 분석 허용"):
                    Inbox(write).event(ident,kind="consent",allowed=not state["allowed"])
                    st.rerun()
                for note in state["notes"]:
                    st.text(note)
                with st.form(f"note_{ident}",clear_on_submit=True):
                    note=st.text_area("개인 메모 (AI에 전송하지 않음)",max_chars=4000)
                    if st.form_submit_button("메모 저장") and note.strip():
                        Inbox(write).event(ident,kind="note",text=note.strip())
                        st.rerun()
    except (RuntimeError,ValueError,requests.RequestException):
        st.error("비공개 GitHub 수집함에 연결하지 못했습니다. 접근 권한과 토큰 만료 여부를 확인하세요.")
