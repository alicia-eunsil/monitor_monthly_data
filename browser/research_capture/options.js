document.querySelector("form").onsubmit = async event => {
  event.preventDefault();
  const input = document.querySelector("#key");
  const status = document.querySelector("[role=status]");
  if (!input.value.trim().startsWith("github_pat_")) {
    status.textContent = "저장소 하나에 한정된 fine-grained 토큰을 사용하세요.";
    return;
  }
  await chrome.storage.local.set({githubToken:input.value.trim()});
  await chrome.storage.local.remove(["token","webBase","webKey"]);
  input.value = "";
  document.querySelector("[role=status]").textContent = "설정을 저장했습니다. 기사 탭에서 확장 버튼을 눌러보세요.";
};
