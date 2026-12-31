# 내 연구실: 크롬 → 비공개 GitHub Issues → 기존 Streamlit

소스 저장소는 그대로이고 기사 한 건을 `alicia-eunsil/research-inbox`의 이슈 하나로 저장합니다. 핀이 성공을 확인할 때만 대기열에서 제거합니다. 정상 저장 시 PC 수신기나 열린 Streamlit 화면은 필요 없습니다.

1. GitHub Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token. **Only select repositories → research-inbox**. 코드 저장소나 Contents 권한을 주지 마세요. 웹 조회용은 Issues **Read-only**, 핀·PC·담당자용은 각각 Issues **Read and write**. 이 권한은 쓰기만이 아니라 이슈 읽기·수정도 허용합니다. 토큰은 용도별로 따로 발급하고 만료 시 교체하세요.
2. 크롬 확장 관리에서 기존 핀을 **삭제하지 말고 새로고침**한 후 옵션에 핀용 토큰을 넣습니다. 이전 서버 주소나 페어링 코드는 필요 없습니다. 저장 시 URL·제목·선택 문장 또는 기사 영역이 비공개 저장소로 전송됩니다. 저장소가 공개로 바뀌면 새 전송을 거부합니다. 저장소 자체를 공개로 바꾸면 기존 콘텐츠는 공개되므로 비공개를 유지하세요.
3. 기존 Streamlit 앱 Settings → Secrets에 `RESEARCH_READ_TOKEN`을 추가합니다. 기존 Secrets는 지우지 않습니다. 담당자 기능을 사용할 때는 `RESEARCH_OWNER_TOKEN`, 별도의 `RESEARCH_OWNER_PASSWORD`도 설정합니다. 예: `RESEARCH_READ_TOKEN = "조회용 토큰"`. 기존 웹 로그인 사용자는 기사 제목·링크·분석 결과를 읽을 수 있고, 추가 담당자 인증 후 메모와 AI 전달 허용을 관리합니다. 메모를 포함한 이슈 내용은 비공개 저장소 권한자에게 보입니다.
4. 리서치 노트 상단 **수집함 전체 분석 → ② 종합 보고서 요청 (담당자)**에서 분석 대상 건수를 확인하고, 담당자 비밀번호와 일괄 동의로 보고서를 요청합니다. 개인 메모·링크만 있는 기사·요청 후 추가된 기사는 제외합니다. PC에서 `RESEARCH_WORKER_TOKEN` 설정 후 바탕화면 바로가기 **내 연구실 분석** 또는 `python scripts/research_worker.py`를 실행하면 종합 요청 한 건을 처리합니다. `--watch`는 계속 대기, `--single-article`은 하단 선택 기능에서 허용한 개별 기사 분석 전용입니다. 한 PC에서 한 인스턴스만 실행하세요. 중간 결과는 GitHub 비공개 요청의 댓글과 Git 제외 로컬 캐시에 저장합니다. 실패 시 재실행하고 웹에서 **결과 새로고침**을 누르세요.
5. 이전 로컬 기사 복사는 선택 사항입니다. `python scripts/research_worker.py --import-articles`는 로컬 기사와 본문을 비공개 저장소에 복사합니다. 메모와 과거 분석은 복사하지 않고 로컬 원본은 변경하지 않습니다.

GitHub API 한도에 도달하면 크롬은 대기열을 보관합니다. 개인용 소규모 수집함에 맞춰 구현했으며 여러 기기에서 같은 순간에 같은 기사를 저장하면 중복될 수 있습니다. 비밀키는 채팅·Git 커밋에 넣지 마세요.

완료된 보고서는 **종합 해석과 근거 / 주로 활용한 데이터** 두 탭으로 봅니다. 인용 기사 수는 중복을 제거한 기사 수이며 식별된 발표 수는 기사에서 확인되는 기관·발표 제목·발표일 조합 수입니다. 발표 식별 정보가 없으면 추정하지 않습니다. 저장된 본문·발췌문에서 추출하므로 실제 원자료를 독립 검증한 결과는 아닙니다.
