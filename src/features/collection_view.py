import hmac
from html import escape
import re
import streamlit as st

from src.services.github_inbox import Inbox
from src.services.inbox_report import cards_for, inventory, jobs, request_report, snapshot, UNKNOWN


def preview(text):
    first=re.split(r"(?<=[.!?。])\s+|\n+",text.strip(),maxsplit=1)[0]
    if len(first)<=140:
        return first
    shortened=first[:140].rsplit(" ",1)[0].rstrip()
    return shortened+"…"


def render_findings(job,cards):
    sections={"핵심 발견":"trends","해석 시 유의점":"limits","업무 적용·후속 질문":"next_questions"}
    section=st.radio("읽을 내용",list(sections),horizontal=True,key=f"reading_{job['id']}")
    findings=job["report"][sections[section]]
    if not findings:
        st.caption("이 보고서에는 해당 항목이 없습니다.")
        return
    for number,item in enumerate(findings,1):
        full=item["text"].strip()
        lead=preview(full)
        sources=[cards[ident] for ident in dict.fromkeys(item["articles"]) if ident in cards]
        st.markdown(f"<p><strong>{number:02d} · {escape(lead)}</strong></p>",unsafe_allow_html=True)
        with st.expander(f"{number:02d} 자세히 보기 · 근거 기사 {len(sources)}건"):
            if lead!=full:
                st.markdown(f"<p>{escape(full)}</p>",unsafe_allow_html=True)
            if not sources:
                st.caption("표시할 근거 기사 링크가 없습니다.")
            for card in sources:
                st.link_button(f"기사 #{card['id']} · {card['title']}",card["url"])


def render_collection(inbox,rows,write,password):
    entries,key=snapshot(rows)
    history=jobs(inbox)
    current=next((item for item in history if item["snapshot"]==key and item["status"] in {"pending","complete"}),None)
    with st.container(border=True):
        st.caption(f"저장 {len(rows)}건 · 본문 또는 발췌문 {len(entries)}건 · 내용 없는 기사 {len(rows)-len(entries)}건 제외")
        if not entries:
            st.info("① 기사 저장 · 크롬 핀으로 본문이나 발췌문을 한 건 이상 저장하세요. 링크만으로는 분석할 수 없습니다.")
        elif current and current["status"]=="pending":
            st.info("③ 요청 접수됨 · 바탕화면의 ‘내 연구실 분석’을 더블클릭하세요. 이미 실행 중이면 기다렸다가 완료 메시지가 나오면 여기서 ‘결과 새로고침’을 누르세요.")
        elif current:
            st.success("④ 분석 완료 · 아래 ‘완료된 보고서’에서 결과를 읽으세요. PC 작업자를 다시 켤 필요가 없습니다.")
        if entries and not current:
            if write and password:
                with st.expander("② 종합 보고서 요청 (담당자)",expanded=True):
                    st.caption("현재 본문·발췌문이 있는 기사 전체를 PC Codex에 전달합니다. 개인 메모와 이후 추가된 기사는 제외합니다. 아래에서 한 번 동의하면 기사마다 따로 허용할 필요가 없습니다.")
                    with st.form("authorize_snapshot_"+key):
                        entered=st.text_input("전체 분석 담당자 비밀번호",type="password")
                        consent=st.checkbox(f"표시된 {len(entries)}건의 AI 전달에 동의합니다.")
                        if st.form_submit_button("수집함 종합 보고서 요청"):
                            if consent and entered and hmac.compare_digest(entered.encode(),password.encode()):
                                request_report(Inbox(write),rows)
                                st.rerun()
                            else:
                                st.warning("담당자 비밀번호와 전달 동의를 확인하세요.")
            else:
                st.caption("분석 요청에는 담당자 토큰과 비밀번호 설정이 필요합니다.")
        if st.button("결과 새로고침",key="refresh_collection"):
            st.rerun()
        if not current and history and history[0]["status"]=="changed":
            st.warning("요청 후 기사 내용이 바뀌어 이전 요청을 중단했습니다. 현재 범위로 다시 요청하세요.")
        completed=[item for item in history if item["status"]=="complete"]
        if not completed:
            st.caption("아직 완성된 종합 보고서가 없습니다.")
            return
        by_id={item["id"]:item for item in completed}
        selected=st.selectbox("완료된 보고서",list(by_id),format_func=lambda ident:
                              f"보고서 #{ident} · 기사 {by_id[ident]['included']}건")
        job=by_id[selected]
        st.caption(f"이 보고서의 분석 범위: 기사 {job['included']}건 / 내용 없음 {job['excluded']}건 제외"
                   + (" · 현재 수집함과 다른 시점의 보고서" if job["snapshot"]!=key else ""))
        cards=cards_for(inbox,job)
        groups=inventory(cards.values())
        reading,usage=st.tabs(["종합 해석과 근거","주로 활용한 데이터"])
        with reading:
            render_findings(job,cards)
        with usage:
            with_source=sum(bool(card["sources"]) for card in cards.values())
            st.caption(f"데이터 인용 기사 {with_source}건 / 전체 {len(cards)}건 · 자료명을 펼치면 기사별 근거를 볼 수 있어요.")
            for group in groups:
                count=len(group["articles"])
                releases=len(group["releases"])
                release_label=f"식별된 발표 {releases}건" if releases and group["name"]!=UNKNOWN else "발표 건수 미확인"
                with st.expander(f"{group['name']} · 인용 기사 {count}건 · {release_label}"):
                    for use in group["uses"]:
                        card=cards[use["id"]]
                        st.text(f"기사 #{card['id']} · {card['title']}")
                        st.write(card["url"])
                        st.text(" · ".join(f"{label}: {use[field] or '미확인'}" for field,label in
                                          (("agency","기관"),("indicator","지표"),("period","기준시점"),("region","지역"))))
                        st.text("활용: "+(use["purpose"] or "미확인"))
                        st.text("기사 근거: "+use["evidence"])
                        st.text("발표: "+(use["release_title"] or "미확인")+" / "+(use["release_date"] or "미확인"))
                        if use["source_url"]:
                            st.text("기사에 기재된 원자료 주소: "+use["source_url"])
            with st.expander("집계 기준"):
                st.write("같은 기사 안의 중복 인용은 한 건으로 셉니다. 기관·발표명·발표일이 모두 같으면 같은 발표입니다. 기사에 적힌 내용을 집계한 것으로 원자료를 독립 검증한 결과는 아닙니다.")
