"""Clone a GitHub repo and walk its source files."""

import re
import subprocess
from pathlib import Path

from repolens import config


def parse_repo_url(url):
    """'https://github.com/psf/requests(.git)' or 'psf/requests' -> ('psf', 'requests')"""
    cleaned_url = url.strip().rstrip("/")
    if cleaned_url.endswith(".git"):
        cleaned_url = cleaned_url[:-4]

    match = re.search(r"(?:github\.com[/:])?([\w.-]+)/([\w.-]+)$", cleaned_url)
    if match is None:
        raise ValueError(f"can't parse a GitHub repo from: {url}")

    owner = match.group(1)
    name = match.group(2)
    return owner, name


def repo_id(owner, name):
    """one string id we use everywhere (also the qdrant collection name)"""
    return f"{owner}__{name}".lower()


def clone_or_pull(url):
    """shallow clone the repo, or pull if we already have it. returns (local_path, commit_sha)"""
    owner, name = parse_repo_url(url)
    local_path = config.REPOS_DIR / owner / name
    local_path.parent.mkdir(parents=True, exist_ok=True)

    if (local_path / ".git").exists():
        print(f"[repo] already cloned, pulling latest: {local_path}")
        subprocess.run(["git", "-C", str(local_path), "pull", "--depth", "1", "-q"], check=True)
    else:
        clone_url = f"https://github.com/{owner}/{name}.git"
        print(f"[repo] cloning {clone_url}")
        subprocess.run(["git", "clone", "--depth", "1", "-q", clone_url, str(local_path)], check=True)

    sha_result = subprocess.run(
        ["git", "-C", str(local_path), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    )
    commit_sha = sha_result.stdout.strip()
    return local_path, commit_sha


def is_test_file(relative_parts):
    in_test_dir = any(part in config.TEST_DIRS for part in relative_parts[:-1])
    file_name = relative_parts[-1]
    looks_like_test = file_name.startswith("test_") or file_name.endswith("_test.py") or file_name == "conftest.py"
    return in_test_dir or looks_like_test


def iter_source_files(repo_path, extensions, include_tests=False):
    """yield (absolute_path, relative_path_str) for every file we want to index"""
    repo_path = Path(repo_path)
    for file_path in sorted(repo_path.rglob("*")):
        if not file_path.is_file():
            continue

        relative_parts = file_path.relative_to(repo_path).parts
        in_skipped_dir = any(part in config.SKIP_DIRS for part in relative_parts)
        if in_skipped_dir:
            continue

        if not include_tests and is_test_file(relative_parts):
            continue

        if file_path.suffix not in extensions:
            continue

        if file_path.stat().st_size > config.MAX_FILE_BYTES:
            continue

        relative_path = "/".join(relative_parts)
        yield file_path, relative_path
