import hmac
import streamlit as st

from src.services.github_inbox import Inbox
from src.services.inbox_report import cards_for, inventory, jobs, request_report, snapshot, UNKNOWN


def render_collection(inbox,rows,write,password):
    entries,key=snapshot(rows)
    history=jobs(inbox)
    current=next((item for item in history if item["snapshot"]==key and item["status"] in {"pending","complete"}),None)
    with st.container(border=True):
        st.caption(f"저장 {len(rows)}건 · 본문 또는 발췌문 {len(entries)}건 · 내용 없는 기사 {len(rows)-len(entries)}건 제외")
        if not entries:
            st.info("전체 분석을 요청하려면 기사 본문이나 발췌문을 한 건 이상 저장하세요. 링크만으로는 분석할 수 없습니다.")
        elif current and current["status"]=="complete":
            st.info("현재 수집함의 전체 분석이 완료됐습니다. 아래에서 보고서를 확인하세요.")
        if current and current["status"]=="pending":
            st.info("PC 분석 대기 또는 처리 중입니다. PC 작업자가 완료한 뒤 결과를 새로고침하세요.")
        if st.button("결과 새로고침",key="refresh_collection"):
            st.rerun()
        if entries and not current:
            if write and password:
                with st.expander("담당자 · 전체 분석 요청"):
                    st.caption("요청 시점에 본문·발췌문이 있는 모든 기사를 PC Codex에 전달합니다. 개별 기사 허용 여부와 별도의 일괄 동의이며 개인 메모·이후 추가된 기사는 제외합니다.")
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
            for field,label in (("trends","기사들을 함께 읽으면"),("limits","비교의 한계와 데이터 공백"),("next_questions","업무 적용과 후속 질문")):
                st.markdown(f"**{label}**")
                for item in job["report"][field]:
                    st.text(item["text"])
                    for ident in dict.fromkeys(item["articles"]):
                        if ident in cards:
                            card=cards[ident]
                            st.text(f"근거 #{ident} · "+card["title"])
                            st.write(card["url"])
        with usage:
            st.caption("기사 수는 같은 기사 내 중복 인용을 제외합니다. 발표 수는 기사에 적힌 기관·발표명·발표일이 모두 같은 경우 한 건으로 셉니다. 원자료를 직접 검증한 횟수는 아닙니다.")
            with_source=sum(bool(card["sources"]) for card in cards.values())
            st.write(f"데이터 인용을 찾은 기사 {with_source}건 · 인용을 찾지 못한 기사 {len(cards)-with_source}건")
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
