from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kosis_client import KosisClient
from src.services.analysis_publish import PARTIAL_FAILURE_EXIT, configured_datasets, publish

KEY_NAMES = ("api_key", "API_KEY", "KOSIS_API_KEY")


def load_kosis_key(project: Path, home: Path) -> str:
    for path in (project / ".streamlit/secrets.toml", home / ".streamlit/secrets.toml"):
        try:
            with path.open("rb") as handle:
                secrets = tomllib.load(handle)
        except (OSError, ValueError):
            continue
        for name in KEY_NAMES:
            value = secrets.get(name)
            if isinstance(value, str) and value.strip():
                return value.strip()

    for name in KEY_NAMES:
        value = os.getenv(name, "").strip()
        if value:
            return value

    try:
        lines = (project / ".env").read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        return ""
    for line in lines:
        name, separator, value = line.partition("=")
        if separator and name.strip() in KEY_NAMES:
            value = value.strip().strip("'\"")
            if value:
                return value
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="KOSIS 통계의 GitHub 분석용 CSV와 JSON 생성")
    parser.add_argument("--pilot", action="store_true", help="경기도 월별 경제활동인구만 수집")
    parser.add_argument("--full", action="store_true", help="과거 전체 기간을 다시 조회해 정정 여부 확인")
    parser.add_argument("--dataset", choices=[f"{scope}/{cfg.key}" for scope, cfg in configured_datasets()],
                        help="선택한 데이터셋만 수집")
    parser.add_argument("--outdir", type=Path, help="출력 경로 (기본: ai_analysis, 시범: data/ai_analysis_pilot)")
    args = parser.parse_args()
    key = load_kosis_key(ROOT, Path.home())
    if not key:
        parser.error("KOSIS API 키가 없습니다. 환경변수 또는 로컬 .env / .streamlit/secrets.toml을 확인하세요.")
    root = args.outdir or (Path("data/ai_analysis_pilot") if args.pilot else Path("ai_analysis"))
    if args.pilot and root.resolve() == (ROOT / "ai_analysis").resolve():
        parser.error("시범 수집의 출력 경로는 정식 ai_analysis와 분리하세요.")
    if args.pilot and args.dataset not in {None, "province/activity"}:
        parser.error("시범 수집은 province/activity만 지원합니다.")
    client = KosisClient(api_key=key, halfyear_api_code="S")
    manifest = publish(root, client.fetch, pilot=args.pilot, full=args.full, dataset=args.dataset)
    entries = manifest["datasets"]
    selected = [entries[args.dataset]] if args.dataset else entries.values()
    return PARTIAL_FAILURE_EXIT if any(entry["status"] == "failed" for entry in selected) else 0


if __name__ == "__main__":
    raise SystemExit(main())
