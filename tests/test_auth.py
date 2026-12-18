"""API authentication, session cookie, Host/Origin checks and source URL rules."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app import config, ingest
from app.main import app

BACKEND = Path(__file__).resolve().parents[1] / "backend"


class ApiAuthTests(unittest.TestCase):
    def setUp(self):
        self._saved = (config.AUTH_DISABLED, config.AUTH_OPERATOR_TOKEN,
                       config.AUTH_VIEWER_TOKEN, config.ALLOW_PRIVATE_SOURCES)
        config.AUTH_DISABLED = False
        config.AUTH_OPERATOR_TOKEN = "op-secret"
        config.AUTH_VIEWER_TOKEN = "viewer-secret"

    def tearDown(self):
        (config.AUTH_DISABLED, config.AUTH_OPERATOR_TOKEN,
         config.AUTH_VIEWER_TOKEN, config.ALLOW_PRIVATE_SOURCES) = self._saved

    def test_api_is_open_only_when_explicitly_disabled(self):
        config.AUTH_DISABLED = True
        config.AUTH_OPERATOR_TOKEN = ""
        config.AUTH_VIEWER_TOKEN = ""
        self.assertEqual(TestClient(app).get("/api/models").status_code, 200)

    def test_token_is_required_by_default_at_startup(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("CROWD_AUTH")}
        env["CROWD_ALLOWED_HOSTS"] = "127.0.0.1,localhost,testserver"
        code = ("import sys; sys.path.insert(0, r'%s'); from app import auth, config; "
                "print(bool(config.AUTH_OPERATOR_TOKEN), config.AUTH_GENERATED, "
                "auth.configured())" % BACKEND)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, env=env, timeout=60)
        self.assertEqual(out.stdout.strip(), "True True True")

    def test_reads_need_a_token_and_writes_need_the_operator_role(self):
        client = TestClient(app)

        self.assertEqual(client.get("/api/models").status_code, 401)
        self.assertEqual(client.get("/api/models",
                                    headers={"x-api-key": "nope"}).status_code, 401)
        self.assertEqual(client.get("/api/models",
                                    headers={"x-api-key": "viewer-secret"}).status_code, 200)
        self.assertEqual(client.get("/api/models",
                                    headers={"authorization": "Bearer viewer-secret"}).status_code, 200)
        self.assertEqual(client.put("/api/models", json={"name": "yolo26n.pt"},
                                    headers={"x-api-key": "viewer-secret"}).status_code, 403)

    def test_query_string_token_is_not_accepted(self):
        client = TestClient(app)
        self.assertEqual(client.get("/api/models?token=viewer-secret").status_code, 401)
        self.assertEqual(client.get("/api/models?token=op-secret").status_code, 401)

    def test_login_sets_session_cookie(self):
        client = TestClient(app)
        r = client.post("/api/session", json={"token": "viewer-secret"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("godavari_session", r.cookies)
        self.assertEqual(client.get("/api/models").status_code, 200)
        self.assertEqual(client.put("/api/models", json={"name": "yolo26n.pt"}).status_code, 403)
        self.assertEqual(client.post("/api/session", json={"token": "wrong"}).status_code, 401)

    def test_cross_origin_write_is_rejected(self):
        client = TestClient(app)
        r = client.post("/api/session", json={"token": "op-secret"},
                        headers={"Origin": "https://attacker.example"})
        self.assertEqual(r.status_code, 403)
        r = client.put("/api/models", json={"name": "yolo26n.pt"},
                       headers={"X-API-Key": "op-secret", "Origin": "https://attacker.example"})
        self.assertEqual(r.status_code, 403)

    def test_unknown_host_is_rejected(self):
        client = TestClient(app)
        r = client.get("/api/health", headers={"Host": "attacker.example"})
        self.assertEqual(r.status_code, 400)

    def test_health_and_static_stay_public(self):
        client = TestClient(app)
        self.assertEqual(client.get("/api/health").status_code, 200)
        self.assertEqual(client.get("/static/app.js").status_code, 200)

    def test_docs_are_not_public_when_auth_is_on(self):
        client = TestClient(app)
        self.assertEqual(client.get("/docs").status_code, 401)
        self.assertEqual(client.get("/openapi.json").status_code, 401)


class SourceUrlTests(unittest.TestCase):
    def setUp(self):
        self._saved = config.ALLOW_PRIVATE_SOURCES
        config.ALLOW_PRIVATE_SOURCES = False

    def tearDown(self):
        config.ALLOW_PRIVATE_SOURCES = self._saved

    def test_internal_addresses_are_refused(self):
        for url in ("rtsp://127.0.0.1:554/live",
                    "http://169.254.169.254/latest/meta-data/",
                    "http://[::1]:8000/",
                    "rtsp://10.0.0.5/live"):
            with self.assertRaises(ValueError, msg=url):
                ingest.validate_source(url)

    def test_private_lan_allowed_only_by_explicit_setting(self):
        config.ALLOW_PRIVATE_SOURCES = True
        self.assertEqual(ingest.validate_source("rtsp://10.0.0.5/live"),
                         "rtsp://10.0.0.5/live")
        with self.assertRaises(ValueError):
            ingest.validate_source("rtsp://127.0.0.1:554/live")
