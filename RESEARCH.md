# 내 연구실: 크롬 → 비공개 GitHub Issues → 기존 Streamlit

소스 저장소는 그대로이고 기사 한 건을 `alicia-eunsil/research-inbox`의 이슈 하나로 저장합니다. 핀이 성공을 확인할 때만 대기열에서 제거합니다. 정상 저장 시 PC 수신기나 열린 Streamlit 화면은 필요 없습니다.

1. GitHub Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token. **Only select repositories → research-inbox**. 코드 저장소나 Contents 권한을 주지 마세요. 웹 조회용은 Issues **Read-only**, 핀·PC·담당자용은 각각 Issues **Read and write**. 이 권한은 쓰기만이 아니라 이슈 읽기·수정도 허용합니다. 토큰은 용도별로 따로 발급하고 만료 시 교체하세요.
2. 크롬 확장 관리에서 기존 핀을 **삭제하지 말고 새로고침**한 후 옵션에 핀용 토큰을 넣습니다. 이전 서버 주소나 페어링 코드는 필요 없습니다. 저장 시 URL·제목·선택 문장 또는 기사 영역이 비공개 저장소로 전송됩니다. 저장소가 공개로 바뀌면 새 전송을 거부합니다. 저장소 자체를 공개로 바꾸면 기존 콘텐츠는 공개되므로 비공개를 유지하세요.
3. 기존 Streamlit 앱 Settings → Secrets에 `RESEARCH_READ_TOKEN`을 추가합니다. 기존 Secrets는 지우지 않습니다. 담당자 기능을 사용할 때는 `RESEARCH_OWNER_TOKEN`, 별도의 `RESEARCH_OWNER_PASSWORD`도 설정합니다. 예: `RESEARCH_READ_TOKEN = "조회용 토큰"`. 기존 웹 로그인 사용자는 기사 제목·링크·분석 결과를 읽을 수 있고, 추가 담당자 인증 후 메모와 AI 전달 허용을 관리합니다. 메모를 포함한 이슈 내용은 비공개 저장소 권한자에게 보입니다.
4. 담당자 PC에서 환경변수 `RESEARCH_WORKER_TOKEN`을 설정한 뒤 프로젝트 루트에서 `python scripts/research_worker.py --watch`를 실행합니다(한 PC에서 한 인스턴스). 허용된 기사와 허용된 과거 자료만 기존 구독 Codex에 전달하며 메모는 포함하지 않습니다. 옵션 없이 한 건만 처리합니다. 이미 분석한 기사는 건너뜁니다. 실패 시 PC 작업자만 중지하고 웹 저장은 계속됩니다. 분석 후 결과 저장 직전 중단되면 재실행 시 AI 호출이 반복될 수 있습니다.
5. 이전 로컬 기사 복사는 선택 사항입니다. `python scripts/research_worker.py --import-articles`는 로컬 기사와 본문을 비공개 저장소에 복사합니다. 메모와 과거 분석은 복사하지 않고 로컬 원본은 변경하지 않습니다.

GitHub API 한도에 도달하면 크롬은 대기열을 보관합니다. 개인용 소규모 수집함에 맞춰 구현했으며 여러 기기에서 같은 순간에 같은 기사를 저장하면 중복될 수 있습니다. 비밀키는 채팅·Git 커밋에 넣지 마세요.
