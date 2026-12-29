import hmac
import os

import requests
import streamlit as st

from src.services.github_inbox import Inbox, related


def setting(name):
    if os.getenv(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name,""))
    except (FileNotFoundError,KeyError):
        return ""


def render_research():
    st.title("내 연구실")
    token=setting("RESEARCH_READ_TOKEN")
    if not token:
        st.info("아직 웹 수집함을 연결하지 않았습니다. 앱 관리자가 Streamlit Secrets에 RESEARCH_READ_TOKEN을 설정해야 합니다.")
        return
    try:
        inbox=Inbox(token)
        rows=inbox.articles()
        query=st.text_input("기사 제목·주소 검색").strip().casefold()
        index={item["id"]:item for item in rows if query in (item["title"]+" "+item["url"]).casefold()}
        if not index:
            st.info("검색 결과가 없습니다." if query else "아직 저장된 기사가 없습니다.")
            return
        ident=st.selectbox("기사 수집함",list(index),format_func=lambda key:index[key]["title"])
        row=index[ident]
        state=inbox.state(row)
        st.link_button("원문 기사",row["url"])
        status="분석 완료" if state["result"] else "링크만 저장" if not row["body"] else "PC 분석 대기" if state["allowed"] else "AI 미허용"
        st.caption(f"{row['saved']} · {status}")
        if state["result"]:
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
        for other in related(rows,row)[:3]:
            st.link_button(f"관련 기사 #{other['id']}: {other['title']}",other["url"])
        password=setting("RESEARCH_OWNER_PASSWORD")
        write=setting("RESEARCH_OWNER_TOKEN")
        if password and write:
            with st.expander("담당자 전용 · 분석 허용 및 개인 메모"):
                entered=st.text_input("담당자 비밀번호",type="password")
                if not entered or not hmac.compare_digest(entered.encode(),password.encode()):
                    return
                if row["body"] and st.button("AI 전달 취소" if state["allowed"] else "AI 전달 허용"):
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
