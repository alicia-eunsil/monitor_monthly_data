import unittest
from unittest.mock import Mock,patch

from scripts import research_worker
from src.services.github_inbox import Inbox,MARK,unpack


class InboxTests(unittest.TestCase):
    def test_private_only(self):
        with patch.object(Inbox,"request",return_value={"private":False,"has_issues":True}),self.assertRaises(ValueError):
            Inbox("dummy")

    def test_duplicates_and_unmarked_records(self):
        self.assertEqual(unpack("unrelated issue"),{})
        with patch.object(Inbox,"request",return_value={"private":True,"has_issues":True}) as api:
            inbox=Inbox("dummy")
            payload={"url":"https://example.org/test#selection","title":"기사","body":"본문","scope":"excerpt"}
            with patch.object(inbox,"articles",return_value=[]):
                inbox.capture(payload)
            saved=api.call_args.kwargs["json"]["body"]
            self.assertTrue(saved.startswith(MARK))
            self.assertEqual(unpack(saved)["url"],"https://example.org/test")
            with patch.object(inbox,"articles",return_value=[unpack(saved)]):
                inbox.capture(payload)
            self.assertEqual(api.call_count,2)

    def test_worker_only_approved_input_and_skip_completed(self):
        inbox=Mock()
        inbox.articles.return_value=[{"id":1,"body":"기사","title":"재발견","scope":"excerpt"}]
        inbox.state.return_value={"allowed":False,"result":None,"notes":["비밀"]}
        with patch.object(research_worker,"analyze",return_value={"summary":"요약"}) as ai:
            self.assertFalse(research_worker.work(inbox))
            ai.assert_not_called()
            inbox.state.return_value["allowed"]=True
            self.assertTrue(research_worker.work(inbox))
            self.assertNotIn("비밀",str(ai.call_args))
            inbox.event.assert_called_once()
            inbox.state.return_value["result"]={"summary":"요약"}
            self.assertFalse(research_worker.work(inbox))
            ai.assert_called_once()
