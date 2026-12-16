from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.infographic_state import file_digest, load_json, status_rows
from src.features.monthly_analysis import CORE, month_stamp
from src.features.monthly_content import published_reports, save_feedback
from src.features.monthly_report import run_content
from src.services.codex_client import CodexError


def statistics_inputs(root, requested_month):
    manifest = load_json(root/"manifest.json")
    month = month_stamp(requested_month or manifest["datasets"]["province/activity"]["latest_period"]).strftime("%Y-%m")
    entries = {}
    for name, entry in manifest["datasets"].items():
        history = [item for item in entry["files"] if item["kind"] == "history"]
        if entry["status"] == "success":
            for item in history:
                relative = Path(item["path"])
                path = (root/relative).resolve()
                if (relative.parts[:1] != ("datasets",) or not path.is_relative_to(root)
                        or path.stat().st_size != item["bytes"] or file_digest(path) != item["sha256"]):
                    raise ValueError(f"데이터 체크섬 불일치: {relative}")
        entries[name] = {key:entry.get(key) for key in ("status","title","frequency","source_url","row_count")} | {"history":history}
    return month, {"period":month,"mode":manifest.get("mode"),"datasets":entries}


def validate_evidence(evidence):
    if any(value["period"] > evidence["period"] for value in evidence["coverage"].values()):
        raise ValueError("기준월 이후 데이터가 포함되었습니다.")
    if any(f"activity.{code}.{kind}" not in evidence["facts"] for code in CORE for kind in ("level","yoy")):
        raise ValueError("필수 지표 또는 전년 비교가 누락되었습니다.")


def references(root, month):
    base = root/"reference"
    guidance = base/"analysis_guidelines.md"
    reports = [path for path in sorted((base/"reports").glob("*"))
               if path.suffix in {".md",".txt"} and path.is_file()
               and re.match(r"^\d{4}-\d{2}[-_]",path.name) and path.name[:7] < month]
    feedback = [path for path in sorted((root/"feedback").glob("*"))
                if path.suffix in {".md",".txt"} and path.is_file()
                and re.match(r"^\d{4}-\d{2}[-_]",path.name) and path.name[:7] < month]
    context = {"analysis_guidelines.md":guidance.read_text(encoding="utf-8")[:5000]} if guidance.is_file() else {}
    context.update({name:[{"file":path.name,"text":path.read_text(encoding="utf-8")[:2400]} for path in paths[-4:]]
                    for name,paths in (("reports",reports),("feedback",feedback))})
    return context


def main():
    parser=argparse.ArgumentParser(description="경기도 월간 고용 심층 분석 및 ChatGPT 자료 제작")
    parser.add_argument("--month",help="기준월 YYYY-MM. 생략하면 최신월")
    parser.add_argument("--use-existing",action="store_true",help="저장된 원자료 사용")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--regenerate-all","--force",dest="regenerate",action="store_const",const="all")
    mode.add_argument("--status",action="store_true",help="분석 진행 상태와 완료 파일만 조회")
    mode.add_argument("--feedback",help="기준월 분석에 대한 피드백 저장")
    parser.add_argument("--data-root",type=Path,default=ROOT/"ai_analysis")
    parser.add_argument("--output",type=Path,default=ROOT/"ai_analysis/reports/monthly")
    args=parser.parse_args()
    root,output=args.data_root.resolve(),args.output.resolve()
    try:
        if args.status:
            for path,state in status_rows(output,args.month):
                if state["recipe"].get("mode")=="content":
                    print(f"{state['recipe']['period']} · {state['status']} · {path}")
            for folder,_ in published_reports(output):
                if not args.month or folder.parent.name==args.month:
                    print(f"완료 결과: {folder}")
            return 0
        if args.feedback is not None:
            if not args.month:
                raise ValueError("피드백에는 --month가 필요합니다.")
            print(save_feedback(root,args.month,args.feedback))
            return 0
        if not args.use_existing:
            subprocess.run([sys.executable,str(ROOT/"scripts/collect_api.py"),"--outdir",str(root)],cwd=ROOT,check=True)
        month,inputs=statistics_inputs(root,args.month)
        run_content(args,root,output,month,inputs,validate_evidence,references)
    except (CodexError, ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"중단: {error}",file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("중단: 완료한 단계는 다음 실행에서 재사용합니다.",file=sys.stderr)
        return 130
    return 0


if __name__=="__main__":
    raise SystemExit(main())
