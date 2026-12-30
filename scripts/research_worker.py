import argparse
import os
from pathlib import Path
import sqlite3
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.services.github_inbox import Inbox, related
from src.services.inbox_report import process
from src.services.research_library import analyze, analysis_input


def work(inbox):
    rows=inbox.articles()
    for row in reversed(rows):
        state=inbox.state(row)
        if not row["body"] or not state["allowed"] or state["result"]:
            continue
        earlier=[]
        for other in related(rows,row):
            if other["body"] and inbox.state(other)["allowed"]:
                earlier.append((other,None))
                if len(earlier)==3:
                    break
        result=analyze(analysis_input(row,earlier))
        latest=inbox.state(dict(row,comments=True))
        if latest["allowed"] and not latest["result"] and all(inbox.state(dict(other,comments=True))["allowed"] for other,_ in earlier):
            inbox.event(row["id"],kind="analysis",result=result)
        return True
    return False


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--watch",action="store_true")
    mode.add_argument("--single-article",action="store_true",help="기존 개별 기사 분석 한 건 처리")
    mode.add_argument("--import-articles",action="store_true",help="이전 로컬 기사만 비공개 저장소로 복사")
    args=parser.parse_args()
    inbox=Inbox(os.environ["RESEARCH_WORKER_TOKEN"])
    if args.import_articles:
        path=ROOT/"data/research/knowledge.sqlite3"
        with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as db:
            db.row_factory=sqlite3.Row
            for row in db.execute("SELECT title,url,body,scope FROM articles ORDER BY id"):
                inbox.capture(dict(row))
        return
    while True:
        done=work(inbox) if args.single_article else process(inbox,ROOT/"data/research/collection-cache")
        if not args.watch and not args.single_article:
            print("전체 분석 요청 처리 완료. 웹에서 결과를 확인하세요." if done else "대기 중인 전체 분석 요청이 없습니다.")
        if not args.watch:
            return
        if not done:
            time.sleep(300)


if __name__=="__main__":
    main()
