"""Where pull requests are read from and commented on: Bitbucket Cloud or GitHub.

Both clients take the same calls and return pull requests and comments in the
same shape, so a command only picks one. `--platform` picks it; without the
flag, `PLATFORM` in the environment or `.env` does; without either, Bitbucket.
"""
from __future__ import annotations

from prdetect import settings
from prdetect.bitbucket.client import DEFAULT_WORKSPACE, Bitbucket, BitbucketError
from prdetect.github.client import DEFAULT_OWNER, GitHub, GitHubError

NAMES = ("bitbucket", "github")
PLATFORM = "PLATFORM"
ERRORS = (BitbucketError, GitHubError)
STATES = ("OPEN", "MERGED", "DECLINED", "SUPERSEDED")


def default() -> str:
    name = (settings.get(PLATFORM) or "bitbucket").strip().lower()
    if name not in NAMES:
        raise SystemExit(f"{PLATFORM}={name}: expected one of {', '.join(NAMES)}")
    return name


def owner(platform: str) -> str:
    """The Bitbucket workspace or GitHub owner a repository is under unless one is named."""
    return DEFAULT_OWNER if platform == "github" else DEFAULT_WORKSPACE


def client(platform: str) -> Bitbucket | GitHub:
    return GitHub.from_env() if platform == "github" else Bitbucket.from_env()


def add_arguments(parser) -> None:
    """`--platform` and `--workspace`, as every command that reaches a repository takes them."""
    parser.add_argument("--platform", choices=NAMES, default=default(),
                        help=f"where the pull requests are; defaults to {PLATFORM} in .env, else bitbucket")
    parser.add_argument("--workspace", help="the Bitbucket workspace or GitHub owner; "
                                            f"defaults to {DEFAULT_WORKSPACE} or {DEFAULT_OWNER}")
