#!/usr/bin/env python3
"""Interactive backdated commit pipeline for Applied-NLP-Foundations-Production-Pipelines.

Standard library only. Run from VS Code after extracting the ZIP:
    python backdate_commit_pipeline.py
"""
import os
import json
import random
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
START = datetime(2026, 11, 1)
TOTAL_DAYS = 15
ROOT_FILES = [".gitignore", "README.md", "repo_metadata.json", "backdate_commit_pipeline.py"]
TZ_SUFFIX = "+05:30"
MIN_MINUTE = 9 * 60 + 15    # 09:15
MAX_MINUTE = 22 * 60 + 45   # 22:45


def git(*args, env=None, check=True):
    return subprocess.run(["git", *args], cwd=str(ROOT), env=env, check=check,
                          capture_output=True, text=True)


def ensure_repo():
    if not (ROOT / ".git").exists():
        git("init")
        print("Initialized empty git repository.")
    has_head = git("rev-parse", "--verify", "HEAD", check=False).returncode == 0
    if has_head:
        git("branch", "-M", "main")
    else:
        git("symbolic-ref", "HEAD", "refs/heads/main")
    print("Active branch: main")


def ask_int(prompt):
    while True:
        raw = input(prompt).strip()
        try:
            return int(raw)
        except ValueError:
            print("  Please enter a whole number.")


def read_commit_messages(day_dir):
    meta = json.loads((day_dir / "metadata.json").read_text(encoding="utf-8"))
    return list(meta["commit_messages"]), meta["date"]


def day_files(day_dir, day_index):
    files = sorted(
        p.relative_to(ROOT).as_posix()
        for p in day_dir.rglob("*")
        if p.is_file() and p.name != "CHANGELOG.md" and "__pycache__" not in p.parts
    )
    if day_index == 1:
        files = [f for f in ROOT_FILES if (ROOT / f).exists()] + files
    return files


def split_groups(files, n):
    """Return a list of file-groups, at most n groups; extras become changelog commits."""
    if n >= len(files):
        return [[f] for f in files]
    base, rem = divmod(len(files), n)
    groups, idx = [], 0
    for i in range(n):
        size = base + (1 if i < rem else 0)
        groups.append(files[idx: idx + size])
        idx += size
    return groups


def pick_times(date_str, n):
    pool = range(MIN_MINUTE, MAX_MINUTE + 1)
    minutes = sorted(random.sample(pool, n)) if n <= len(pool) else sorted(random.choices(pool, k=n))
    stamps = []
    for m in minutes:
        hh, mm = divmod(m, 60)
        ss = random.randint(0, 59)
        stamps.append(f"{date_str}T{hh:02d}:{mm:02d}:{ss:02d}{TZ_SUFFIX}")
    return stamps


def message_for(messages, k):
    if k < len(messages):
        return messages[k]
    return f"{messages[k % len(messages)]} (follow-up {k // len(messages) + 1}.{k % len(messages) + 1})"


def append_changelog(day_dir, day_label, stamp, message):
    path = day_dir / "CHANGELOG.md"
    if not path.exists():
        path.write_text(f"# {day_label} Changelog\n\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"- {stamp}: {message}\n")
    return path.relative_to(ROOT).as_posix()


def has_staged_changes():
    return git("diff", "--cached", "--quiet", check=False).returncode != 0


def commit(paths, message, stamp, day_dir, day_label):
    if paths:
        git("add", "--", *paths)
    if not has_staged_changes():
        cl = append_changelog(day_dir, day_label, stamp, message)
        git("add", "--", cl)
    env = os.environ.copy()
    env["GIT_AUTHOR_DATE"] = stamp
    env["GIT_COMMITTER_DATE"] = stamp
    git("commit", "-m", message, env=env)


def main():
    ensure_repo()
    while True:
        min_c = ask_int("Enter minimum commits per day (e.g., 1): ")
        max_c = ask_int("Enter maximum commits per day (e.g., 8): ")
        if 1 <= min_c <= max_c:
            break
        print("  Invalid range: require 1 <= min <= max. Try again.")

    summary = []
    for i in range(1, TOTAL_DAYS + 1):
        label = f"Day-{i:02d}"
        day_dir = ROOT / label
        messages, date_str = read_commit_messages(day_dir)
        n = random.randint(min_c, max_c)
        files = day_files(day_dir, i)
        groups = split_groups(files, n)
        stamps = pick_times(date_str, n)
        for k in range(n):
            paths = groups[k] if k < len(groups) else []
            commit(paths, message_for(messages, k), stamps[k], day_dir, label)
        summary.append((label, date_str, n))
        print(f"{label} ({date_str}): {n} commit(s)")

    print("\n+---------+------------+---------+")
    print("| Day     | Date       | Commits |")
    print("+---------+------------+---------+")
    for label, date_str, n in summary:
        print(f"| {label:<7} | {date_str} | {n:>7} |")
    print("+---------+------------+---------+")
    print(f"| Total commits: {sum(s[2] for s in summary):<20}|")
    print("+----------------------------------+")
    print("\nNext steps:")
    print("  git remote add origin https://github.com/<your-username>/Applied-NLP-Foundations-Production-Pipelines.git")
    print("  git push -u origin main")


if __name__ == "__main__":
    main()
