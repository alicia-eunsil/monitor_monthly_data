const prefix = "pending_";
const repo = "https://api.github.com/repos/alicia-eunsil/research-inbox";
const mark = "<!-- research-inbox:v1 -->\n";
let sending;

async function badge(text, title) {
  await chrome.action.setBadgeText({text});
  await chrome.action.setTitle({title});
}

async function deliver() {
  const items = await chrome.storage.local.get(null);
  const queue = Object.keys(items).filter(key => key.startsWith(prefix)).sort();
  if (!queue.length) return;
  if (!items.githubToken) {
    await badge("설정", "웹 저장 설정이 필요합니다. 자료는 대기열에 있습니다.");
    return;
  }
  async function api(path, data) {
    const response = await fetch(repo+path, {
      method:data ? "POST" : "GET", headers: {"Content-Type":"application/json", Authorization:"Bearer "+items.githubToken},
      body:data ? JSON.stringify(data) : undefined, signal: AbortSignal.timeout(15000), credentials:"omit",redirect:"error",cache:"no-store"
    });
    if (!response.ok) throw new Error("GitHub "+response.status);
    return response.json();
  }
  const info = await api("");
  if (info.private !== true || !info.has_issues) throw new Error("비공개 수집함이 아닙니다.");
  const saved = new Set();
  for (let page=1;;page++) {
    const issues=await api("/issues?state=all&per_page=100&page="+page);
    for (const issue of issues) {
      if (!issue.pull_request && issue.body?.startsWith(mark)) {
        try { const record=JSON.parse(issue.body.slice(mark.length)); if(record.kind==="article") saved.add(record.url); } catch {}
      }
    }
    if (issues.length<100) break;
  }
  for (const key of queue) {
    const article=items[key];
    const url=new URL(article.url);
    url.hash="";
    if (!saved.has(url.href)) {
      const issue=await api("/issues",{title:(article.title || url.hostname).slice(0,240),
        body:mark+JSON.stringify({kind:"article",url:url.href,scope:article.scope,body:article.body})});
      if (!issue.number) throw new Error("저장 확인 실패");
      saved.add(url.href);
    }
    await chrome.storage.local.remove(key);
  }
  await badge("✓","연구실에 저장했습니다.");
}

function flush() {
  if (!sending) sending = deliver().catch(() => badge("대기","웹 연결·저장 키를 확인하세요. 자동 재시도합니다."))
    .finally(() => {sending = null;});
  return sending;
}

chrome.runtime.onInstalled.addListener(() => {
  chrome.alarms.create("deliver",{periodInMinutes:1});
  chrome.runtime.openOptionsPage();
});
chrome.runtime.onStartup.addListener(() => {chrome.alarms.create("deliver",{periodInMinutes:1}); flush();});
chrome.alarms.onAlarm.addListener(alarm => {if (alarm.name === "deliver") flush();});
chrome.storage.onChanged.addListener(changes => {if (changes.githubToken) flush();});
chrome.action.onClicked.addListener(async tab => {
  try {
    if (!/^https?:\/\//i.test(tab.url || "")) return badge("×","웹 기사 탭에서 눌러주세요.");
    const payload = {url:tab.url,title:(tab.title || "").slice(0,500),body:"",scope:"link"};
    if (payload.url.length > 8192) return badge("×","주소가 너무 길어 저장하지 않았습니다.");
    try {
      const [frame] = await chrome.scripting.executeScript({target:{tabId:tab.id},func:() => {
        const selected = window.getSelection()?.toString().trim();
        if (selected) return {scope:"excerpt",body:selected.slice(0,24000)};
        const body = (document.querySelector("article, [itemprop=articleBody], #dic_area, #articleBodyContents")?.innerText || "").trim().slice(0,24000);
        return {scope:body ? "article" : "link",body};
      }});
      Object.assign(payload,frame.result);
    } catch { /* Restricted article tabs can still be saved as links. */ }
    await chrome.storage.local.set({[prefix+Date.now()+"_"+crypto.randomUUID()]:payload});
    await flush();
  } catch { await badge("!","브라우저에 저장하지 못했습니다. 저장 공간을 확인하세요."); }
});
