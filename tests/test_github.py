"""The GitHub client against a fake GitHub: the same calls and shapes as the Bitbucket one."""
from __future__ import annotations

import io
import json
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from prdetect import platforms
from prdetect.bitbucket import comment
from prdetect.bitbucket.fetch import build_case
from prdetect.github.client import GitHub, GitHubError

HEAD = "a" * 40
BASE = "b" * 40
DIFF = """diff --git a/app.py b/app.py
index 1111111..2222222 100644
--- a/app.py
+++ b/app.py
@@ -1,2 +1,3 @@
 def pay(amount):
+    check(amount)
     return charge(amount)
"""
FILES = {"app.py": "def pay(amount):\n    check(amount)\n    return charge(amount)\n", "lib.py": "x = 1\n"}


def _pr(number: int, merged: bool = False) -> dict:
    return {"number": number, "title": f"PR {number}", "body": None, "html_url": f"https://github.com/o/r/pull/{number}",
            "merged_at": "2026-01-01T00:00:00Z" if merged else None,
            "head": {"sha": HEAD, "ref": f"feature-{number}"}, "base": {"sha": BASE, "ref": "main"}}


def _tarball() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, text in {**FILES, "logo.png": "\x00\xff"}.items():
            data = text.encode("latin-1") if name.endswith(".png") else text.encode()
            info = tarfile.TarInfo(f"o-r-aaaaaaa/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class FakeGitHub(BaseHTTPRequestHandler):
    requests: list = []
    rate_limited_once = False
    fail_post = False
    slow_post = False

    def log_message(self, *args) -> None:
        pass

    def _send(self, status: int, body, headers: dict | None = None, raw: bytes | None = None) -> None:
        data = raw if raw is not None else json.dumps(body).encode()
        self.send_response(status)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        return json.loads(self.rfile.read(int(self.headers["Content-Length"])))

    def do_GET(self) -> None:
        FakeGitHub.requests.append(("GET", self.path, None, self.headers.get("Accept"),
                                    self.headers.get("Authorization")))
        if FakeGitHub.rate_limited_once:
            FakeGitHub.rate_limited_once = False
            self._send(403, {"message": "API rate limit exceeded"},
                       {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(time.time()))})
            return
        host = f"http://{self.headers['Host']}"
        if self.path.startswith("/repos/o/r/pulls?"):
            if "page=2" in self.path:
                self._send(200, [_pr(1), _pr(9, merged=True)])
            else:
                self._send(200, [_pr(3), _pr(5)],
                           {"Link": f'<{host}/repos/o/r/pulls?state=open&page=2>; rel="next", <{host}/x>; rel="last"'})
        elif self.path == "/repos/o/r/pulls/3":
            if self.headers.get("Accept") == "application/vnd.github.diff":
                self._send(200, None, raw=DIFF.encode())
            else:
                self._send(200, _pr(3))
        elif self.path == f"/repos/o/r/tarball/{HEAD}":
            self._send(302, None, {"Location": f"{host}/codeload/o-r-{HEAD}.tar.gz"}, raw=b"")
        elif self.path == f"/codeload/o-r-{HEAD}.tar.gz":
            self._send(200, None, raw=_tarball())
        elif self.path.startswith("/repos/o/r/issues/3/comments"):
            self._send(200, [{"id": 11, "body": "someone else"}, {"id": 12, "body": comment.HEADING + "\n\nold"}])
        else:
            self._send(404, {"message": "Not Found"})

    def do_POST(self) -> None:
        FakeGitHub.requests.append(("POST", self.path, self._body(), None, None))
        if FakeGitHub.slow_post:
            time.sleep(1.0)
        if FakeGitHub.fail_post:
            self._send(500, {"message": "boom"})
        else:
            self._send(201, {"id": 42, "body": "hello"})

    def do_PATCH(self) -> None:
        FakeGitHub.requests.append(("PATCH", self.path, self._body(), None, None))
        self._send(200, {"id": 12, "body": "again"})


@pytest.fixture
def github(tmp_path):
    FakeGitHub.requests = []
    FakeGitHub.rate_limited_once = FakeGitHub.fail_post = FakeGitHub.slow_post = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGitHub)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield GitHub("token", cache_dir=tmp_path / "cache", api=f"http://127.0.0.1:{server.server_port}",
                 timeout=0.3, retry_wait=0.0, max_wait=0.0)
    server.shutdown()


def test_open_pull_requests_come_from_every_page_lowest_first_in_the_bitbucket_shape(github):
    pulls = github.pull_requests("o", "r")
    assert [pr["id"] for pr in pulls] == [1, 3, 5, 9]
    assert pulls[1] == {"id": 3, "title": "PR 3", "description": "",
                        "source": {"commit": {"hash": HEAD}, "branch": {"name": "feature-3"}},
                        "destination": {"commit": {"hash": BASE}, "branch": {"name": "main"}},
                        "links": {"html": {"href": "https://github.com/o/r/pull/3"}}}
    assert FakeGitHub.requests[0][1] == "/repos/o/r/pulls?state=open&per_page=100"
    assert FakeGitHub.requests[0][4] == "Bearer token"


def test_a_description_reads_as_bitbucket_would_give_it():
    from prdetect.github.client import _pull
    assert _pull({**_pr(1), "body": "line one\r\nline two\n"})["description"] == "line one\nline two"


def test_merged_and_declined_are_closed_pull_requests_told_apart(github):
    assert [pr["id"] for pr in github.pull_requests("o", "r", "MERGED")] == [9]
    assert [pr["id"] for pr in github.pull_requests("o", "r", "DECLINED")] == [1, 3, 5]
    assert "state=closed" in FakeGitHub.requests[0][1]
    with pytest.raises(GitHubError, match="no SUPERSEDED"):
        github.pull_requests("o", "r", "SUPERSEDED")


def test_a_pull_request_becomes_a_case_from_its_diff_and_tarball(github):
    pull = github.pull_request("o", "r", 3)
    diff = github.diff("o", "r", pull)
    tree = github.tree("o", "r", pull["source"]["commit"]["hash"])
    assert tree == FILES, "the top folder is dropped and binary files are left out"
    row = build_case(pull, diff, tree, {"head_commit": HEAD[:12], "is_defective": False, "findings": []})
    assert row["case_id"] == "PR-3" and row["changed_files"] == ["app.py"] and row["added_lines"] == {"app.py": [2]}
    assert row["head_commit"] == HEAD and row["pull_request"]["url"] == "https://github.com/o/r/pull/3"
    assert any(r[3] == "application/vnd.github.diff" for r in FakeGitHub.requests)


def test_diff_and_tree_are_cached_under_their_commits(github):
    pull = github.pull_request("o", "r", 3)
    github.diff("o", "r", pull), github.tree("o", "r", HEAD)
    before = len(FakeGitHub.requests)
    github.diff("o", "r", pull), github.tree("o", "r", HEAD)
    assert len(FakeGitHub.requests) == before


def test_a_rate_limited_read_waits_and_asks_again(github):
    FakeGitHub.rate_limited_once = True
    assert github.pull_request("o", "r", 3)["id"] == 3
    assert len(FakeGitHub.requests) == 2


def test_comments_are_the_conversation_and_ours_is_found_and_updated(github):
    assert [c["id"] for c in github.comments("o", "r", 3) if comment.is_ours(c)] == [12]
    assert comment.upsert(github, "o", "r", 3, comment.HEADING + "\n\nnew") == ("updated", 12)
    assert FakeGitHub.requests[-1][:3] == ("PATCH", "/repos/o/r/issues/comments/12",
                                           {"body": comment.HEADING + "\n\nnew"})


def test_a_new_comment_is_posted_in_the_conversation(github):
    assert github.post_comment("o", "r", 3, "hello") == {"id": 42, "content": {"raw": "hello"}}
    assert FakeGitHub.requests[-1][:3] == ("POST", "/repos/o/r/issues/3/comments", {"body": "hello"})


def test_a_failed_post_is_not_retried(github):
    FakeGitHub.fail_post = True
    with pytest.raises(GitHubError, match="HTTP 500") as raised:
        github.post_comment("o", "r", 3, "hello")
    assert raised.value.status == 500
    assert len([r for r in FakeGitHub.requests if r[0] == "POST"]) == 1


def test_a_post_that_times_out_is_not_asked_again(github):
    FakeGitHub.slow_post = True
    with pytest.raises(GitHubError, match="running the command again finds it"):
        github.post_comment("o", "r", 3, "hello")
    assert len([r for r in FakeGitHub.requests if r[0] == "POST"]) == 1


def test_the_token_is_required(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="missing GITHUB_TOKEN"):
        GitHub.from_env(tmp_path / ".env", cache_dir=None)
    (tmp_path / ".env").write_text("GITHUB_TOKEN=secret\n")
    assert GitHub.from_env(tmp_path / ".env", cache_dir=None).cache_dir is None


def test_the_platform_comes_from_the_environment_and_defaults_to_github(monkeypatch, tmp_path):
    monkeypatch.setattr(platforms.settings.paths, "ENV_FILE", tmp_path / ".env")
    monkeypatch.delenv("PLATFORM", raising=False)
    assert platforms.default() == "github" and platforms.owner("github") == "muhammeddurmazce"
    monkeypatch.setenv("PLATFORM", "Bitbucket")
    assert platforms.default() == "bitbucket"
    monkeypatch.setenv("PLATFORM", "gitlab")
    with pytest.raises(SystemExit, match="expected one of"):
        platforms.default()


def test_fetch_with_pull_reads_only_that_pull_request_and_keeps_the_full_cases_file(github, tmp_path, monkeypatch):
    from prdetect.cli import fetch
    monkeypatch.setattr(fetch.platforms, "client", lambda platform: github)
    monkeypatch.setattr(fetch.paths, "CASES", tmp_path / "cases")
    full = fetch.paths.cases_file("r")
    full.parent.mkdir()
    full.write_text("every pull request\n")
    assert fetch.main(["--repo", "r", "--platform", "github", "--workspace", "o",
                       "--pull", "3", "--pull", "3", "--answer-key", str(tmp_path / "none.json")]) == 0
    assert full.read_text() == "every pull request\n"
    rows = [json.loads(line) for line in (tmp_path / "cases" / "r.PR-3.jsonl").read_text().splitlines()]
    assert [row["case_id"] for row in rows] == ["PR-3"] and rows[0]["head_commit"] == HEAD
    assert not any(r[1].startswith("/repos/o/r/pulls?") for r in FakeGitHub.requests), "the list is not read"
