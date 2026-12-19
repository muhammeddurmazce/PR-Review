"""Access to GitHub: pull requests, their diffs, the tree at a commit, and PR comments.

It does what `prdetect.bitbucket.client` does, through the GitHub REST API, and
returns every pull request and comment in the shape that client returns, so
building a case and finding our comment do not depend on the platform.
Everything it does is a read, except creating or updating one general comment
in a pull request's conversation (`post_comment`, `update_comment`), which only
`prdetect.cli.comment --post` calls. On GitHub those are issue comments; it never
touches review comments on lines, and never approves, merges, closes or changes
code.

A pull request costs two requests, as on Bitbucket: its diff, and one tarball of
its head commit for the whole tree. Responses are cached on disk under the commit
they belong to.
"""
from __future__ import annotations

import http.client
import io
import json
import re
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from email.message import Message
from pathlib import Path

from prdetect import paths, settings

DEFAULT_OWNER = "muhammeddurmazce"
API = "https://api.github.com"
TOKEN = "GITHUB_TOKEN"
JSON = "application/vnd.github+json"
DIFF = "application/vnd.github.diff"
NEXT = re.compile(r'<([^>]+)>;\s*rel="next"')
# GitHub knows open and closed; merged and declined are closed ones told apart by merged_at.
STATES = {"OPEN": "open", "MERGED": "closed", "DECLINED": "closed"}


class GitHubError(SystemExit):
    """A request that failed for good. `status` is the HTTP status, or None when nothing answered."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _pull(pr: dict) -> dict:
    """A GitHub pull request in the shape the Bitbucket client returns."""
    return {
        "id": pr["number"],
        "title": pr.get("title") or "",
        # GitHub keeps the line ending a body was written with, and its last newline; Bitbucket does neither.
        "description": (pr.get("body") or "").replace("\r\n", "\n").rstrip("\n"),
        "source": {"commit": {"hash": pr["head"]["sha"]}, "branch": {"name": pr["head"]["ref"]}},
        "destination": {"commit": {"hash": pr["base"]["sha"]}, "branch": {"name": pr["base"]["ref"]}},
        "links": {"html": {"href": pr.get("html_url") or ""}},
    }


def _comment(comment: dict) -> dict:
    """A GitHub issue comment in the shape the Bitbucket client returns."""
    return {"id": comment["id"], "content": {"raw": comment.get("body") or ""}}


def _text_files(archive: bytes) -> dict[str, str]:
    """Every text file in a tarball, by path below its top folder. Binary files are left out."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            path = member.name.split("/", 1)[1] if "/" in member.name else member.name
            try:
                files[path] = tar.extractfile(member).read().decode("utf-8")
            except UnicodeDecodeError:
                continue
    return files


class GitHub:
    def __init__(self, token: str, cache_dir: Path | None = paths.GITHUB_CACHE, api: str = API,
                 timeout: float = 120.0, retry_wait: float = 1.0, max_wait: float = 3600.0):
        self._auth = f"Bearer {token}"
        self.cache_dir = cache_dir
        self.api = api.rstrip("/")
        self.timeout = timeout
        self.retry_wait = retry_wait
        self.max_wait = max_wait

    @classmethod
    def from_env(cls, env_file: Path | None = None,
                 cache_dir: Path | None = paths.GITHUB_CACHE) -> "GitHub":
        """The token from the environment, else from the project's `.env`."""
        token = settings.load(env_file).get(TOKEN)
        if not token:
            raise SystemExit(f"missing {TOKEN} (environment or {env_file or paths.ENV_FILE})")
        return cls(token, cache_dir)

    # -- transport ---------------------------------------------------------------

    def _wait(self, attempt: int, retry_after: str | None = None, reset: str | None = None) -> None:
        if retry_after:
            delay = float(retry_after)
        elif reset:
            delay = float(reset) - time.time() + 1
        else:
            delay = self.retry_wait * 2 ** (attempt + 1)
        time.sleep(min(max(delay, 0.0), self.max_wait))

    def _request(self, method: str, url: str, body: dict | None = None,
                 accept: str = JSON) -> tuple[bytes, Message]:
        """One request, retried when it is safe to ask again; the body and the headers.

        A rate limit is retried for every method -- a 429, or a 403 that says it is
        one -- after the wait GitHub names: the request was not processed. A server
        error, a timeout or a dropped connection is retried only for GET and PATCH,
        which can be repeated without effect. A POST is not retried, because one
        that got no answer may still have created its comment -- and running the
        command again finds that comment instead of adding a second.
        """
        repeatable = method in ("GET", "PATCH")
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Authorization": self._auth, "Accept": accept, "User-Agent": "prdetect",
                   "X-GitHub-Api-Version": "2022-11-28"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        for attempt in range(6):
            request = urllib.request.Request(url, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return response.read(), response.headers
            except urllib.error.HTTPError as error:
                retry_after = error.headers.get("Retry-After")
                exhausted = error.headers.get("X-RateLimit-Remaining") == "0"
                limited = error.code == 429 or (error.code == 403 and (retry_after or exhausted))
                server = repeatable and error.code in (500, 502, 503, 504)
                if (limited or server) and attempt < 5:
                    self._wait(attempt, retry_after, error.headers.get("X-RateLimit-Reset") if exhausted else None)
                    continue
                detail = error.read().decode(errors="replace")[:300]
                raise GitHubError(f"{method} {url}: HTTP {error.code} {detail}", error.code) from error
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as error:
                if repeatable and attempt < 5:
                    self._wait(attempt)
                    continue
                hint = ("; the comment may have been created, and running the command again finds it "
                        "instead of adding another") if method == "POST" else ""
                raise GitHubError(f"{method} {url}: {type(error).__name__}: {error}{hint}") from error
        raise GitHubError(f"{method} {url}: gave up after retries")

    def _get(self, url: str, accept: str = JSON) -> bytes:
        return self._request("GET", url, accept=accept)[0]

    def _pages(self, url: str) -> list[dict]:
        values: list[dict] = []
        while url:
            body, headers = self._request("GET", url)
            values.extend(json.loads(body))
            found = NEXT.search(headers.get("Link") or "")
            url = found.group(1) if found else ""
        return values

    def _cached(self, key: str, fetch) -> bytes:
        if self.cache_dir is None:
            return fetch()
        path = self.cache_dir / key
        if path.exists():
            return path.read_bytes()
        data = fetch()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return data

    # -- pull requests -----------------------------------------------------------

    def pull_requests(self, owner: str, repo: str, state: str = "OPEN") -> list[dict]:
        """Every pull request in `state`, lowest number first. Never cached: the list changes."""
        if state not in STATES:
            raise GitHubError(f"GitHub has no {state} pull requests; use one of {', '.join(STATES)}")
        query = urllib.parse.urlencode({"state": STATES[state], "per_page": 100})
        pulls = self._pages(f"{self.api}/repos/{owner}/{repo}/pulls?{query}")
        if state != "OPEN":
            pulls = [pr for pr in pulls if bool(pr.get("merged_at")) == (state == "MERGED")]
        return sorted((_pull(pr) for pr in pulls), key=lambda pr: pr["id"])

    def pull_request(self, owner: str, repo: str, pull_id: int) -> dict:
        """One pull request as it is now. Never cached: its head branch can move."""
        return _pull(json.loads(self._get(f"{self.api}/repos/{owner}/{repo}/pulls/{pull_id}")))

    def diff(self, owner: str, repo: str, pull: dict) -> str:
        """The pull request's diff, cached under its head and base commits."""
        source = pull["source"]["commit"]["hash"]
        destination = pull["destination"]["commit"]["hash"]
        key = f"{owner}/{repo}/diff/{pull['id']}-{source}-{destination}.diff"
        url = f"{self.api}/repos/{owner}/{repo}/pulls/{pull['id']}"
        return self._cached(key, lambda: self._get(url, accept=DIFF)).decode("utf-8", errors="replace")

    def tree(self, owner: str, repo: str, commit: str) -> dict[str, str]:
        """Every text file at `commit`, by path. Binary files are left out."""
        key = f"{owner}/{repo}/tree/{commit}.json"

        def fetch() -> bytes:
            files = _text_files(self._get(f"{self.api}/repos/{owner}/{repo}/tarball/{commit}"))
            return json.dumps(files, ensure_ascii=False, sort_keys=True).encode()

        return json.loads(self._cached(key, fetch))

    # -- pull request comments: the only writes ----------------------------------

    def _comments_url(self, owner: str, repo: str, pull_id: int) -> str:
        return f"{self.api}/repos/{owner}/{repo}/issues/{pull_id}/comments"

    def comments(self, owner: str, repo: str, pull_id: int) -> list[dict]:
        """Every comment in the pull request's conversation. Never cached."""
        return [_comment(c) for c in self._pages(self._comments_url(owner, repo, pull_id) + "?per_page=100")]

    def post_comment(self, owner: str, repo: str, pull_id: int, raw: str) -> dict:
        """A new comment in the conversation -- not attached to any file or line -- in markdown."""
        body, _ = self._request("POST", self._comments_url(owner, repo, pull_id), {"body": raw})
        return _comment(json.loads(body))

    def update_comment(self, owner: str, repo: str, pull_id: int, comment_id: int, raw: str) -> dict:
        body, _ = self._request("PATCH", f"{self.api}/repos/{owner}/{repo}/issues/comments/{comment_id}",
                                {"body": raw})
        return _comment(json.loads(body))
