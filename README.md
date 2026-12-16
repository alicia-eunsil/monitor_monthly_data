# 경제활동인구 데이터 모니터링

KOSIS Open API를 사용해 취업/고용 관련 지표를 모니터링하는 Streamlit 앱이다.  
두 가지 조회 범위를 지원한다.

- `전국+17개 시도` 모드: 월별(경제활동인구조사)
- `경기 31개 시군` 모드: 반기별(지역별고용조사)

## 주요 기능

- 데이터셋 5종 모니터링
  - 경제활동인구현황
  - 연령별 취업자
  - 종사상지위별 취업자
  - 산업별 취업자수
  - 직종별 취업자수
- 공통 분석
  - 원자료 추이
  - 전년동월(또는 전년동기) 대비 증감/증감률 추이
  - 전체기간 최고/최저
  - 최근 5년 최고/최저
  - 최신값이 극값 갱신 시 `NEW` 표시
- `NEW HISTORY`
  - 극값 갱신 이력(원자료/증감/증감률, 최고/최저, 전체기간/최근5년)
  - 상세 이벤트는 최신 기준시점 이벤트만 표시
  - 이벤트 분석 차트
- `REPORT`
  - 월별/지역별 브리프 템플릿을 마크다운 리포트로 요약
  - DOCX 다운로드 지원(보고서 편집용)
- `AI INSIGHTS` (환경변수로 표시 제어)
  - 기본은 숨김, `SHOW_AI_FEATURES=true`일 때만 표시
  - 영향요인분해(전국 내 경기도 비중 또는 경기도 내 시군 비중)
  - 영향요인분해(지역별)
  - 규칙 기반 인사이트 + AI 보조 해석
  - 시군 요약 화면에서도 AI 인사이트 표시

## 데이터 소스 (KOSIS)

### 1) 전국+17개 시도 (월별)
- 경제활동인구현황: `DT_1DA7004S`
- 연령별 취업자: `DT_1DA7031S`
- 종사상지위별 취업자: `DT_1DA7035S`
- 산업별 취업자수: `DT_1DA7E33S_NEW`
- 직종별 취업자수: `DT_1DA7E34S_NEW`

### 2) 경기 31개 시군 (반기)
- 경제활동인구현황: `DT_1ES3A01S`
- 연령별 취업자: `DT_1ES3A03_A01S`
- 종사상지위별 취업자: `DT_1ES3A07S`
- 산업별 취업자수: `DT_1ES3A30S`
- 직종별 취업자수: `DT_1ES3A31S`

## 설치

```powershell
cd monitor_monthly_data
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

## API Key 설정

아래 4개 중 하나로 설정하면 된다.

1. 환경변수 `api_key`
2. 환경변수 `API_KEY`
3. Streamlit secrets `api_key`
4. Streamlit secrets `API_KEY`

로컬 예시:

```powershell
$env:api_key="YOUR_KOSIS_API_KEY"
```

Streamlit Cloud 예시:
- App settings > Secrets에 `API_KEY` 또는 `api_key` 등록

OpenAI 키(선택):
- `OPENAI_API_KEY` 또는 `openai_api_key`로 설정

## 실행

```powershell
streamlit run app.py
```

## 동작 메모

- 조회 시 로딩바/상태 문구를 표시한다.
- 초기 로딩 안내 문구: `데이터 불러오는 중... (약 10분 소요예정)`
- `데이터 새로고침` 버튼으로 세션/캐시를 초기화할 수 있다.
- 월별 데이터의 종료시점은 실행 시점 기준 현재월을 사용한다.
- 반기 데이터(경기 31시군)는 실행 시점에 따라 조회 종료 반기를 계산한다.
- `NEW HISTORY > 상세 이벤트`는 최신일 기준 이벤트만 표시한다.

## GitHub 분석용 통계 데이터

`scripts/collect_api.py`는 KOSIS의 공개 집계 통계를 수집해 `ai_analysis/` 아래에 게시용 파일을 작성한다. Streamlit을 실행하거나 OpenAI API를 호출할 필요가 없다. 기존 로컬 Streamlit secrets, 환경변수 또는 `.env`의 `api_key`, `API_KEY`, `KOSIS_API_KEY`를 재사용할 수 있다. 배포 환경의 secrets는 로컬 실행에 전달되지 않는다.

```powershell
python scripts/collect_api.py --pilot
python scripts/collect_api.py
python scripts/collect_api.py --full
python -m unittest discover -s tests -v
```

시범 실행은 경기도 월별 경제활동인구만 수집하고 Git이 무시하는 `data/ai_analysis_pilot/`에 저장한다. 전체 실행은 12개 데이터셋을 각각 최초 수록시점부터 채운다. 다음 실행은 기존 최신 시점에서 2년 전부터 다시 받아 정정분을 비교한다. `--full`은 더 오래된 정정분까지 점검할 때 사용한다. 일부 데이터셋이 실패하면 기존 파일을 보존하고 매니페스트에 실패를 기록하며 종료 코드 `3`으로 알린다.

ChatGPT에서 읽을 때 `ai_analysis/manifest.json`의 데이터셋 상태를 먼저 확인하고, 매니페스트에서 최신 CSV, 연도별 과거 CSV 및 요약 JSON 경로를 찾는다. 큰 CSV는 지역 또는 행 묶음 단위로 추가 분할한다. 구성비와 비교 기간 정의는 `ai_analysis/data_dictionary.md`와 `ai_analysis/analysis_rules.md`를 따른다.

경기도 월별 경제활동인구의 장기 흐름은 `ai_analysis/summary/province/activity/gyeonggi_annual_trend.json` 한 파일에서 읽을 수 있다. 연도별 월평균, 포함한 월, 전년 같은 월들의 평균과의 차이를 제공한다. 일부 월만 수록된 해는 `full_year: false`로 표시한다.

ChatGPT에서 GitHub를 연결한 뒤 이 저장소를 선택한다. 분석 요청에는 저장소 이름과 `ai_analysis/manifest.json` 경로를 넣고, 경기도 장기 분석은 위 연도별 요약을 우선 조회하도록 지정한다. 과거 CSV는 연도별 고정 경로를 사용하며 내용이 같은 파일은 다시 쓰지 않는다. 실행별 스냅샷, 원시 응답, Streamlit 캐시와 시범 수집 파일은 Git에 추가하지 않는다. 수집기에서 CSV와 요약을 분할하는 기준은 파일당 800,000바이트다.

GitHub Actions의 `Collect KOSIS analysis data`는 현재 수동 실행만 지원한다. GitHub 저장소의 Actions Secrets에 `KOSIS_API_KEY`를 등록하고, 테스트 후 `publish`를 선택하면 검증된 데이터와 매니페스트를 `main`에 커밋한다. 브랜치 보호 규칙에 따라 해당 쓰기 작업이 허용되어야 한다. 예약 수집을 승인한 뒤에만 워크플로우에 `schedule`을 추가하고 예약 이벤트에서 게시하도록 조건을 바꾼다.

로컬 검증에 사용한 경기도 공개 원자료 예시는 `data/ai_analysis_public_sample/`에 생성했다. 시범 자료와 정식 게시본의 매니페스트를 구분하므로 시범 자료를 정식 경로에 복사하거나 병합할 필요가 없다.
### 월간 AI 고용 분석

- 실행: `python scripts/generate_monthly_report.py --use-existing --month 2026-10`. `--use-existing`을 빼면 기존 수집기를 먼저 실행한다.
- 상태 조회: `python scripts/generate_monthly_report.py --status --month 2026-10`.
- 로컬 피드백: `python scripts/generate_monthly_report.py --month 2026-10 --feedback "비교 기준을 명확히 표시"`.
- ChatGPT에서 이미지를 제작할 때는 결과 폴더의 `infographic_brief.md`와 `chart_data.xlsx`를 함께 첨부한다.

Streamlit의 **시도·월간 → 요약** 상단에는 공개 검증 보고서의 대표 이슈와 주요 지표, 8개 인사이트(2026년 10월 기준), 보고서와 브리프 보기 및 다운로드가 표시된다. 분석 기준월은 아래 기존 요약의 시도·기준월 선택과 별도다. 시군·반기 요약에는 표시하지 않는다. 웹 서버는 Codex나 수집기를 실행할 필요가 없다.

#### GitHub 반영 범위

- 앱과 보고서 UI: `app.py`, `src/features/monthly_report_view.py`
- 오프라인 분석: `scripts/generate_monthly_report.py`, `src/features/monthly_analysis.py`, `src/features/monthly_content.py`, `src/features/monthly_report.py`, `src/features/infographic_state.py`, `src/services/codex_client.py`, `requirements.txt`
- 최신 검증본: `ai_analysis/reports/monthly/2026-10/20261216T232152Z-report-74966a9f/`의 파일 6개. 다음 달 보고서를 공개할 때는 해당 검증 결과 폴더를 `ai_analysis/reports/monthly/.gitignore`의 허용 목록에 추가한다.
- 지침·테스트: `ai_analysis/reference/analysis_guidelines.md`, `README.md`, 관련 테스트
- 제외: `.env`, 로컬 실행 캐시 `.pipeline`, 사용자 피드백, 수작업 참고 이미지, 기존 이미지 실험 산출물과 중간 보고서. 로컬 원본은 보존한다.

보고서를 새로 공개하기 전에는 `validation.json`의 검증 상태와 파일 체크섬을 확인한다. 사용자 피드백과 보고서 단계를 로컬에서 캐시하며, 웹에 피드백을 자동 게시하지 않는다. 인증이나 사용량 오류 시 다른 API로 전환하지 않는다.
