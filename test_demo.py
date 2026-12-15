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
