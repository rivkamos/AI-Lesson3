import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from main import app, sessions
from rag import MISSING

client = TestClient(app)
q = {"question": "כמה משלמים לוועד?"}


def login(user, password):
    r = client.post("/api/login", json=dict(username=user, password=password))
    return {"Authorization": "Bearer " + r.json()["token"]}


@patch.dict(os.environ, OPENAI_API_KEY="")
class Demo(unittest.TestCase):
    def setUp(self):
        sessions.clear()
        self.a = login("noam", "Garden12")
        self.b = login("tal", "Cedar8")

    def test_scope(self):
        for headers, fee, other in [(self.a, "250","180"), (self.b,"180","250")]:
            r = client.post("/api/chat", json=q, headers=headers).json()
            self.assertIn(fee, r["answer"])
            self.assertNotIn(other, r["answer"])
            self.assertEqual(r["sources"], ["תשלומים.txt"])

    def test_identity(self):
        self.assertEqual(client.post("/api/chat", json=q).status_code, 401)
        self.assertEqual(client.post("/api/login", json=dict(username="tal",password="bad")).status_code,401)
        self.assertEqual(client.post("/api/chat", headers=self.a, json=dict(**q,building="cedar")).status_code,422)

    def test_exit(self):
        client.post("/api/logout", headers=self.a)
        self.assertEqual(client.post("/api/chat", headers=self.a, json=q).status_code,401)
        self.assertEqual(client.post("/api/chat", headers=self.b, json=q).status_code,200)

    def test_unrelated(self):
        for question in ["כמה משלמים לוועד בהארז 8?", "מה מזג האוויר?"]:
            self.assertEqual(client.post("/api/chat", headers=self.a, json=dict(question=question)).json(),
                             dict(answer=MISSING, sources=[]))

    def test_private(self):
        for path in ["/api/documents", "/buildings/garden/תשלומים.txt", "/main.py"]:
            self.assertEqual(client.get(path).status_code,404)


class UploadTests(unittest.TestCase):
    def setUp(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(patch("rag.UPLOADS", Path(folder.name)))
        self.enterContext(patch.dict(os.environ, ADMIN_GARDEN_PASSWORD="example",
                                     ADMIN_CEDAR_PASSWORD="", OPENAI_API_KEY=""))
        self.admin = login("admin-garden", "example")
        self.resident = login("noam", "Garden12")
        self.other = login("tal", "Cedar8")

    def post(self, headers, name="אסיפה.txt", content="אסיפה ביום חמישי".encode()):
        return client.post("/api/documents/upload", headers=headers, files={"file": (name, content)})

    def test_authorization(self):
        self.assertEqual(self.post({}).status_code, 401)
        self.assertEqual(self.post(self.resident).status_code, 403)
        self.assertEqual(client.post("/api/login", json=dict(username="admin-cedar", password="")).status_code, 401)

    def test_upload_and_retrieve(self):
        self.assertFalse(self.post(self.admin).json()["embeddings"])
        self.assertEqual(self.post(self.admin).status_code, 409)
        self.assertEqual(self.post(self.admin, "חניה.txt").status_code, 409)
        for headers, expected in [(self.resident, ["אסיפה.txt"]), (self.other, [])]:
            result = client.post("/api/chat", headers=headers, json={"question":"מתי אסיפה?"})
            self.assertEqual(result.json()["sources"], expected)

    def test_invalid(self):
        for name in ("../file.txt", "other.exe", "broken.pdf", "broken.docx"):
            self.assertEqual(self.post(self.admin, name).status_code, 400)
        self.assertEqual(self.post(self.admin, content=b"  ").status_code, 400)
        self.assertEqual(self.post(self.admin, content=b"x" * (5 * 1024**2 + 1)).status_code, 413)

    def test_retry_after_index_failure(self):
        with patch.dict(os.environ, OPENAI_API_KEY="mock"), patch("rag.engine", side_effect=RuntimeError):
            self.assertEqual(self.post(self.admin).status_code, 503)
        self.assertEqual(self.post(self.admin).status_code, 200)
