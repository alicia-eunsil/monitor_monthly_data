"""One private GitHub issue per article; comments store consent, notes and results."""
import json
import requests

from src.services.research_library import canonical, terms


REPO = "alicia-eunsil/research-inbox"
MARK = "<!-- research-inbox:v1 -->\n"


def unpack(body):
    if not isinstance(body,str) or not body.startswith(MARK):
        return {}
    try:
        data=json.loads(body[len(MARK):])
    except ValueError:
        return {}
    return data if isinstance(data,dict) else {}


class Inbox:
    def __init__(self,token):
        if not token:
            raise ValueError("연구실 전용 GitHub 토큰이 필요합니다.")
        self.headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json"}
        repo=self.request("GET","")
        if repo.get("private") is not True or not repo.get("has_issues"):
            raise ValueError("비공개 저장소와 Issues 설정을 확인하세요.")

    def request(self,method,path,**kwargs):
        response=requests.request(method,"https://api.github.com/repos/"+REPO+path,
                                  headers=self.headers,timeout=(5,30),allow_redirects=False,**kwargs)
        if not 200<=response.status_code<300:
            raise RuntimeError(f"GitHub 응답 {response.status_code}: 저장소 접근 권한·토큰 만료·요청 한도를 확인하세요.")
        return response.json()

    def pages(self,path,**params):
        page=1
        while True:
            rows=self.request("GET",path,params=params|{"per_page":100,"page":page})
            yield from rows
            if len(rows)<100:
                break
            page+=1

    def articles(self):
        rows=[]
        for issue in self.pages("/issues",state="all"):
            item=unpack(issue.get("body"))
            if item.get("kind")!="article" or "pull_request" in issue:
                continue
            try:
                url=canonical(item["url"])
            except (ValueError,KeyError,AttributeError):
                continue
            rows.append({"id":issue["number"],"url":url,"title":issue["title"],"saved":issue["created_at"],
                         "body":str(item.get("body",""))[:24000],"scope":item.get("scope","link"),
                         "comments":issue["comments"]})
        return rows

    def state(self,row):
        events=(unpack(item["body"]) for item in self.pages(f"/issues/{row['id']}/comments")) if row["comments"] else ()
        state={"allowed":False,"notes":[],"result":None}
        for event in events:
            kind=event.get("kind")
            if kind=="consent":
                state["allowed"]=event.get("allowed") is True
            elif kind=="note":
                state["notes"].append(event["text"])
            elif kind=="analysis":
                state["result"]=event["result"]
        return state

    def event(self,ident,**event):
        self.request("POST",f"/issues/{int(ident)}/comments",json={"body":MARK+json.dumps(event,ensure_ascii=False)})

    def capture(self,data):
        url=canonical(data["url"])
        if any(item["url"]==url for item in self.articles()):
            return
        payload={key:data[key] for key in ("scope","body")}
        self.request("POST","/issues",json={"title":data["title"][:240] or url[:240],"body":MARK+json.dumps(
            payload|{"kind":"article","url":url},ensure_ascii=False)})


def related(rows,current):
    words=terms(current["title"]+" "+current["body"][:1500])
    scored=[(len(words & terms(row["title"]+" "+row["body"][:1500])),row["id"],row)
            for row in rows if row["id"]<current["id"]]
    return [row for score,_,row in sorted(scored,reverse=True) if score]
