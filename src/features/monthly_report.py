from __future__ import annotations

from datetime import datetime, timezone
import math
from uuid import uuid4

from src.services.codex_client import Codex
from src.features.infographic_state import StageRun, digest, file_digest, load_json, save_json
from src.features.monthly_analysis import CORE, MONTHLY, build_evidence
from src.features.monthly_content import CORE_IDS, METHODS, choose_issues, enrich, history_for, track_issues, validate_issues


FILES=("monthly_report.md","key_findings.md","analysis.json","chart_data.xlsx","infographic_brief.md")


def number(value):
    return "자료 없음" if value is None else f"{value:,.8f}".rstrip("0").rstrip(".")


def display(fact):
    value=fact["value"]
    return f"{'+' if fact['signed'] and value>0 else ''}{number(value)} {fact['unit']}"


def evidence_table(keys, facts, sources):
    return ["| 지표 | 값 | 관측 시점 | 비교 시점 | 출처 |","|---|---:|---|---|---|",
            *(f"| {facts[key]['label']} | {display(facts[key])} | {facts[key]['period']} | "
              f"{facts[key]['comparison'] or '—'} | [{sources[facts[key]['dataset']]['label']}]"
              f"({sources[facts[key]['dataset']]['url']}) |" for key in keys)]


def describe_trend(item):
    detail=item["trend_stats"]
    if not detail:
        return ["- 과거 추세: 이 이슈에 단일 추세 계열은 없습니다. 선택 차트의 비교기간을 확인하세요."]
    rows=[f"- 관측 시작: {detail['first_period']}.",
          f"- 전년동월 대비 연속 증가 {detail['yoy_streak']['up']}개월·감소 {detail['yoy_streak']['down']}개월."
          f" 전월 대비 연속 증가 {detail['adjacent_streak']['up']}개월·감소 {detail['adjacent_streak']['down']}개월."]
    for key,label in (("all","전체"),("5y","최근 5년"),("10y","최근 10년")):
        extremes=detail["extremes"]
        spans=[f"{label} {name} {number(extremes.get(f'level_{kind}_{key}_value'))}"
               f" {detail['unit']} ({extremes.get(f'level_{kind}_{key}_period') or '자료 없음'})"
               for kind,name in (("max","최고"),("min","최저"))]
        rows.append("- "+" · ".join(spans))
    directions={1:"상승",-1:"하락",0:"보합",None:"자료 부족"}
    rows.append(f"- 12개월 이동평균의 3개월 변화 방향: {directions[detail['smoothed_prior_direction']]} → "
                f"{directions[detail['smoothed_direction']]}.")
    return rows


def workbook(path, data):
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Font, PatternFill

    book=Workbook()
    book.remove(book.active)
    facts=data["facts"]
    sheets={
        "선택차트":(["차트 ID","제목","유형","계열","순서","시점 또는 분류","값","단위","출처 URL"],
                  [(key,item["title"],item["kind"],series["name"],index,point["label"],point["value"],item["unit"],
                    data["coverage"][item["dataset"]]["url"])
                   for key in data["selected_chart_ids"] for item in [data["charts"][key]]
                   for series in item["series"] for index,point in enumerate(series["points"],1)]),
        "검증수치":(["근거 ID","지표","값","단위","시점","비교 시점","출처 URL"],
                   [(key,item["label"],item["value"],item["unit"],item["period"],item["comparison"],
                     data["coverage"][item["dataset"]]["url"]) for key,item in facts.items()]),
        "월별비교":(["자료","지역","지표","분류","기준월","단위","값","전년동월 증감","증감 단위","전년동월 증감률(%)"],
                   [tuple(item[key] for key in ("dataset","region","indicator","category","period","unit","value","yoy","yoy_unit","yoy_pct"))
                    for item in data["monthly_rows"]]),
        "통계계열":(["계열 ID","지표","분류","시점","값","단위"],
                   [(key,details["indicator"],details["category"],point["label"],point["value"],details["unit"])
                    for domain in data["stats"].values() for key,details in domain.items() for point in details["record_history"]]),
        "출처":(["자료","표명","최신 기준","주기","원자료 행 수","주소"],
                [(key,item["label"],item["period"],item["frequency"],item["rows"],item["url"]) for key,item in data["coverage"].items()]),
    }
    for name,(head,rows) in sheets.items():
        sheet=book.create_sheet(name)
        sheet.append(head)
        for row_index,values in enumerate(rows,2):
            sheet.append(tuple(None if value=="" else value for value in values))
            for cell in sheet[row_index]:
                if cell.data_type=="f":
                    cell.data_type="s"
        for cell in sheet[1]:
            cell.font=Font(bold=True,color="FFFFFF")
            cell.fill=PatternFill("solid",fgColor="21483F")
        sheet.freeze_panes="A2"
        sheet.auto_filter.ref=sheet.dimensions
        for cells in sheet.iter_cols(max_row=1):
            sheet.column_dimensions[cells[0].column_letter].width=24
    book.save(path)
    actual=load_workbook(path,read_only=True,data_only=True)
    try:
        for name,(head,rows) in sheets.items():
            source=iter(actual[name].values)
            if next(source)!=tuple(head):
                raise ValueError(f"엑셀 헤더 불일치: {name}")
            for expected,observed in zip(rows,source,strict=True):
                if not all(math.isclose(left,right,rel_tol=1e-12,abs_tol=1e-10)
                           if isinstance(left,(float,int)) and isinstance(right,(float,int))
                           else (None if left=="" else left)==right for left,right in zip(expected,observed,strict=True)):
                    raise ValueError(f"엑셀 재검증 실패: {name}")
    finally:
        actual.close()
    return {name:len(rows) for name,(_,rows) in sheets.items()}


def write_documents(folder, evidence, material, selection):
    facts,charts,sources=material["facts"],material["charts"],evidence["coverage"]
    representative=next(item for item in selection["issues"] if item["id"]==selection["representative"])
    chart_ids=list(dict.fromkeys(key for item in selection["issues"] for key in item["charts"]))
    data=evidence | {"facts":facts,"charts":charts,"seasonality_and_base":material["signals"],
                     "monthly_rows":material["rows"],"analysis_gaps":material["gaps"],
                     "region_count":material["region_count"],"selected_chart_ids":chart_ids,**selection}
    save_json(folder/"analysis.json",data)
    findings=[f"# {evidence['period']} 핵심 인사이트","","**대표 주제: "+representative["headline"]+"**",""]
    for index,item in enumerate(selection["issues"],1):
        findings.extend([f"## {index}. {item['headline']}","",item["finding"],"",
                         f"- 주목할 이유: {item['why']}",f"- 해석과 유의점: {item['interpretation']}",
                         f"- 인포그래픽 활용: {item['suitability']}",
                         f"- 이슈 추적: {item['tracking']}"+(f" (이전 보고 {item['previous_period']})" if item["previous_period"] else ""),
                         *describe_trend(item),"",*evidence_table(item["facts"],facts,sources),""])
    core=evidence_table(CORE_IDS,facts,sources)
    overview=[f"# {evidence['period']} 경기도 월간 종합 고용 분석","","## 주요 고용지표","",*core,"",
              f"전국과 시도 {material['region_count']}곳의 취업자 증감률 비교. 지역·분류별 수치는 엑셀의 월별비교 시트에 있습니다.",""]
    overview+=findings[2:]
    overview+=["## 전 영역 점검","",
               "| 분야 | 경기도 최신 계열 | 가장 큰 전년동월 증감(동일 단위 내) |","|---|---:|---|"]
    for domain,series in evidence["stats"].items():
        ranked=[(key,item) for key,item in series.items() if item["yoy"] is not None and item["category"] not in {"계","전체","합계","총계"}]
        grouped={}
        for key,item in ranked:
            unit=facts[key+".yoy"]["unit"]
            if unit not in grouped or abs(item["yoy"])>abs(grouped[unit][1]["yoy"]):
                grouped[unit]=(key,item)
        top=" / ".join(f"{facts[key+'.level']['label']} {display(facts[key+'.yoy'])}" for key,_ in grouped.values())
        overview.append(f"| {MONTHLY.get(domain,domain)} | {len(series)} | {top or '자료 없음'} |")
    overview+=["","## 과거 이슈와 피드백 적용","",
               f"- 사용한 이전 기준월: {', '.join(selection.get('history_periods',[])) or '없음'}.",
               f"- 반영 대상으로 제공한 사용자 피드백: {selection.get('feedback_count',0)}건.",
               "","## 출처와 사용 시점","",
               *[f"- [{item['label']}]({item['url']}) · {item['period']} · {item['frequency']}" for item in sources.values()],
               "","## 분석 기준 및 한계","",*["- "+line for line in METHODS+material["gaps"]]]

    brief=[f"# {evidence['period']} ChatGPT 인포그래픽 제작 자료","",
           "경기도 고용동향 인포그래픽을 제작하세요. 이 문서와 chart_data.xlsx의 값만 사용하고, 자료에 없는 수치나 원인을 만들지 마세요.",
           "","## 핵심 메시지","",representative["headline"],"",representative["finding"],"",
           "## 주요 고용지표","",*core,"","## 대표 주제의 근거","",
           *evidence_table(representative["facts"],facts,sources),"",*describe_trend(representative),"",
           representative["interpretation"],"","## 추천 시각화와 실제 입력값","",
           representative["suitability"],"",
           "전년동월 증감과 원계열을 다른 축 또는 다른 패널로 나누세요. 단위·비교 시점·출처를 차트에 명시하세요.",""]
    for key in representative["charts"]:
        item=charts[key]
        source=sources[item["dataset"]]
        brief.extend([f"### {item['title']}","",
                      f"추천: {'선 그래프' if item['kind']=='line' else '가로 막대 또는 점 비교'} · 단위 {item['unit']} · "
                      f"엑셀 ID `{key}` · [{source['label']}]({source['url']})","",
                      "| 계열 | 시점 또는 분류 | 값 |","|---|---|---:|"])
        brief.extend(f"| {series['name']} | {point['label']} | {number(point['value'])} |"
                     for series in item["series"] for point in series["points"])
        brief.append("")
    brief.extend(["## 대안 주제","",*[f"- {item['headline']}: {item['suitability']}" for item in selection["issues"]
                      if item["id"]!=representative["id"]],"","## 주의 사항","",*["- "+line for line in METHODS]])
    for name,lines in (("monthly_report.md",overview),("key_findings.md",findings),("infographic_brief.md",brief)):
        (folder/name).write_text("\n".join(lines)+"\n",encoding="utf-8")
    counts=workbook(folder/"chart_data.xlsx",data)
    return {"passed":True,"period":evidence["period"],"issue_count":len(selection["issues"]),
            "verified_refs":sum(len(item["facts"]) for item in selection["issues"]),
            "checked_sheets":counts,"region_count":material["region_count"],
            "sources":sources,"limitations":material["gaps"],
            "files":{name:file_digest(folder/name) for name in FILES}}


def run_content(args,root,output,month,stats_input,validate_evidence,reference_text):
    work=StageRun(output/".pipeline"/month,{"period":month,"mode":"content"},args.regenerate)
    try:
        def compute(_):
            evidence=build_evidence(root,month)
            validate_evidence(evidence)
            return evidence,[]

        evidence,stats_key,_=work.step("statistics","statistics",stats_input | {"seed":work.state["statistics_seed"]},compute)
        material,evidence_key,_=work.step("content_evidence","content_evidence",{"statistics":stats_key,"source":digest(evidence)},
                                         lambda _: (enrich(root,evidence),[]))
        history,feedback=history_for(root,output,month)
        guidance=reference_text(root,month)
        guidance.pop("design_guidelines.md",None)

        def select(_):
            return choose_issues(Codex(),evidence,material,history,feedback,guidance),[]

        selection,insights_key,_=work.step("insights","insights",{"evidence":evidence_key,"history":history,
                                                             "feedback":feedback,"guidance":guidance},select)
        validate_issues(selection,material)
        selection=track_issues(selection,evidence,material,history)
        selection|={"history_periods":list(history),"feedback_count":len(feedback)}

        def documents(folder):
            result=write_documents(folder,evidence,material,selection)
            save_json(folder/"validation.json",result)
            return result,[*FILES,"validation.json"]

        _,key,folder=work.step("documents","documents",{"insights":insights_key,"result":digest(selection)},documents)
        existing=output/work.state.get("publication","")
        if work.state.get("published_key")==key and all((existing/name).is_file() and
                file_digest(existing/name)==file_digest(folder/name) for name in (*FILES,"validation.json")):
            work.update(status="complete")
            print(f"기존 분석 결과: {existing}")
            return
        import shutil
        target=output/month/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-report-"+uuid4().hex[:8])
        draft=target.with_name("."+target.name)
        draft.mkdir(parents=True)
        for name in (*FILES,"validation.json"):
            shutil.copyfile(folder/name,draft/name)
        draft.rename(target)
        work.update(status="complete",publication=target.relative_to(output).as_posix(),published_key=key)
        print(f"분석 완료: {target}",flush=True)
    except (Exception, KeyboardInterrupt):
        work.update(status="interrupted")
        print(f"저장된 진행 상태: {work.path}",flush=True)
        raise
