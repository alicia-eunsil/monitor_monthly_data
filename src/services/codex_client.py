from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


class CodexError(RuntimeError):
    pass


def schema(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


STRING = {"type": "string"}
STRINGS = {"type": "array", "items": STRING}


class Codex:
    flags = ["-c", 'forced_login_method="chatgpt"', "-c", 'model_provider="openai"']

    def __init__(self):
        self.executable = shutil.which("codex")
        if not self.executable:
            raise CodexError("Codex CLI를 찾을 수 없습니다.")
        self.env = {name: value for name, value in os.environ.items()
                    if not re.search(r"API_KEY|TOKEN|SECRET|PASSWORD|^OPENAI_|^CODEX_.*URL", name, re.I)
                    and name.upper() not in {"GH_TOKEN", "ACCESS_CODE"}}
        check = subprocess.run([self.executable, *self.flags, "login", "status"],
                               env=self.env, capture_output=True, timeout=20)
        if check.returncode or b"logged in using chatgpt" not in (check.stdout+check.stderr).lower():
            raise CodexError("Codex ChatGPT 로그인을 확인할 수 없습니다. 일반 터미널에서 codex login을 실행하세요.")

    def request(self, output_schema, instruction, data):
        with TemporaryDirectory(prefix="employment-codex-") as name:
            root = Path(name)
            spec, output = root/"schema.json", root/"output.json"
            spec.write_text(json.dumps(output_schema, ensure_ascii=False), encoding="utf-8")
            command = [
                self.executable, "-a", "never", *self.flags, "-c", 'web_search="disabled"',
                "exec", "--ignore-user-config", "--ephemeral", "--sandbox", "read-only",
                "--skip-git-repo-check", "--color", "never", "--json", "--output-schema", str(spec),
                "-o", str(output),
            ]
            try:
                process = subprocess.run([*command, "-"], cwd=root, env=self.env, capture_output=True, timeout=150,
                                         input=(instruction + "\n" + json.dumps(data, ensure_ascii=False,
                                                allow_nan=False)).encode("utf-8"))
            except subprocess.TimeoutExpired:
                raise CodexError("Codex 응답 시간이 초과되었습니다.") from None
            logs = (process.stdout + process.stderr).lower()
            if any(marker in logs for marker in (b"usage limit", b"rate limit", b"quota exceeded")):
                raise CodexError("Codex 사용량 한도에 도달했습니다.")
            if process.returncode or not output.is_file():
                raise CodexError("Codex 실행에 실패했습니다. ChatGPT 인증 및 연결을 확인하세요.")
            events = [json.loads(line) for line in process.stdout.decode("utf-8").splitlines() if line.startswith("{")]
            if any(event.get("item", {}).get("type") in {"command_execution", "web_search", "mcp_tool_call",
                                                         "dynamic_tool_call", "file_change"} for event in events):
                raise CodexError("Codex 출력에 허용하지 않은 도구 호출이 있습니다.")
            payload = json.loads(output.read_text(encoding="utf-8"))
            if set(payload) != set(output_schema["required"]):
                raise CodexError("Codex JSON 필드가 올바르지 않습니다.")
            return payload
