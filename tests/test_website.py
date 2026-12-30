import asyncio
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import image_sizes
import main
import openworkshop
from pswp import wrap_media


def get(path: str) -> str:
    with main.app.test_client().get(path) as response:
        if response.status_code != 200:
            raise AssertionError((path, response.status_code))
        return response.get_data(as_text=True)


class WebsiteTests(unittest.TestCase):
    def test_pages_and_access(self) -> None:
        for path in ("/", "/experience", "/get/cv", "/papers/witcher_tts"):
            self.assertTrue(get(path))
        client = main.app.test_client()
        self.assertEqual(client.get("/papers/missing").status_code, 404)
        with patch.object(main, "secrets", return_value={"password_cv": "test"}):
            self.assertEqual(client.get("/get/cv/ok").status_code, 403)
            self.assertEqual(client.get("/get/cv/ok?psw=wrong").status_code, 403)

    def test_media(self) -> None:
        html = wrap_media(
            '<p class="original"><img src="/static/img/avatar.webp">'
            '<img src="https://example.org/image.webp"></p>'
            '<a href="/sound.mp3">Listen</a><a href="/video.mp4">Watch</a>'
        )
        self.assertIn('class="original pswp-gallery"', html)
        self.assertIn('data-pswp-height="640"', html)
        self.assertEqual(html.count("data-pswp-width"), 1)
        self.assertIn("<audio ", html)
        self.assertIn("<video ", html)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "missing.webp"
            self.assertIsNone(image_sizes.image_size(path))
            path.write_bytes(b"bad")
            self.assertIsNone(image_sizes.image_size(path))

    def test_paper_cache_invalidation(self) -> None:
        with TemporaryDirectory() as folder, patch.object(main, "PAPERS", Path(folder)):
            path = Path(folder) / "article" / "paper.md"
            path.parent.mkdir()
            path.write_text("first draft", encoding="utf-8")
            self.assertIn("first draft", get("/papers/article"))
            timestamp = path.stat().st_mtime + 2
            path.write_text("second draft", encoding="utf-8")
            os.utime(path, (timestamp, timestamp))
            self.assertIn("second draft", get("/papers/article"))

    def test_concurrent_profile_requests(self) -> None:
        async def steam(*args: str) -> dict[str, Any]:
            await asyncio.sleep(0.05)
            return {"user": {"personaname": "One request"}, "badges": {}, "games": []}

        main._steam_data.cache_clear()
        self.addCleanup(main._steam_data.cache_clear)
        config = {"steam": "test", "steam_id": "test"}
        with (
            patch.object(main, "secrets", return_value=config),
            patch.object(main, "get_user_data", side_effect=steam) as fetch,
            ThreadPoolExecutor(max_workers=3) as pool,
        ):
            pages = list(pool.map(get, ["/cards/steam"] * 6))
            self.assertTrue(all("One request" in page for page in pages))
            fetch.assert_awaited_once()


class WorkshopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stats: dict[str, Any] = {
            "mods_count": 1234,
            "users_count": 10,
            "database_size_direct_bytes": 2048,
            "resources_size_bytes": 1024,
        }
        self.mod = {
            "id": 3,
            "name": "Harmony",
            "game": {"name": "RimWorld"},
            "downloads": 108,
            "public": 0,
            "condition": "published",
            "adult": False,
            "size_direct": 1536,
            "short_description": "<example>",
        }
        self.requests: list[str] = []
        self.status = 200
        fixture = self

        class Manager(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                fixture.requests.append(self.path)
                if self.headers.get("Authorization") or self.headers.get("Cookie"):
                    self.send_error(401)
                    return
                if self.path == "/catalog/statistics":
                    payload = fixture.stats
                elif self.path.startswith("/mods?"):
                    if fixture.status != 200:
                        self.send_error(fixture.status, "internal detail")
                        return
                    payload = {"items": [fixture.mod], "pagination": {"total": 1234}}
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Manager)
        self.addCleanup(server.server_close)
        Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        self.enterContext(patch.object(openworkshop, "API_URL", url))
        openworkshop.load_openworkshop.cache_clear()
        self.addCleanup(openworkshop.load_openworkshop.cache_clear)

    def test_public_card_and_cache(self) -> None:
        with ThreadPoolExecutor(max_workers=3) as pool:
            pages = list(pool.map(get, ["/cards/openworkshop"] * 6))
        self.assertEqual(len(self.requests), 2)
        query = next(urlsplit(path).query for path in self.requests if path.startswith("/mods?"))
        params = parse_qs(query)
        self.assertEqual(params["adult"], ["0"])
        self.assertEqual(params["show_not_public"], ["false"])
        self.assertEqual(params["include"], ["short_description", "game"])
        for page in pages:
            self.assertIn("Harmony", page)
            self.assertIn("RimWorld", page)
            self.assertIn("Публичный", page)
            self.assertIn("1,5 КиБ", page)
            self.assertIn("3 КиБ", page)
            self.assertIn("1 234 мода", page)
            self.assertNotIn("<example>", page)
            self.assertNotIn("apiError", page)

    def test_retry_after_403(self) -> None:
        self.status = 403
        with self.assertLogs("openworkshop", level="WARNING"):
            page = get("/cards/openworkshop")
        self.assertIn("apiError", page)
        self.assertNotIn("internal detail", page)
        self.assertNotIn("127.0.0.1", page)
        self.assertIn("3 КиБ", page)
        self.status = 200
        self.assertIn("Harmony", get("/cards/openworkshop"))

    def test_partial_card(self) -> None:
        self.stats.clear()
        with self.assertLogs("openworkshop", level="WARNING"):
            page = get("/cards/openworkshop")
        self.assertIn("apiError", page)
        self.assertNotIn("0 пользователей", page)
        self.assertIn("Harmony", page)

    def test_restricted_mods_not_rendered(self) -> None:
        for change in ({"public": 1}, {"adult": True}, {"condition": "draft"}):
            mods = openworkshop._build_mods(
                {"items": [self.mod | change], "pagination": {"total": 1}}
            )
            self.assertEqual(mods["mods"], [])
