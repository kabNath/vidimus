#!/usr/bin/env python3
"""Check the DCO sign-off of the commits a pull request adds. Policy: CONTRIBUTING.md, "DCO sign-off".

    python scripts/check_dco.py --base origin/main --head HEAD

It checks the FORM of the statement. It cannot tell whether the statement is true or who typed it.
Exit status: 0 = every commit in scope is signed off (or the policy is not in force yet), 1 = some are not, 2 = usage error.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

BASELINE = ".github/dco-baseline.txt"
SIGN_OFF = re.compile(r"^\s*(?P<name>[^<>]*[^<>\s])\s*<(?P<email>[^<>\s]+@[^<>\s]+)>\s*$")
# Identities that cannot certify anything. A list of known tools, not a detector of every one.
TOOL_EMAIL = re.compile(r"\[bot\]@|@anthropic\.com$|@local$|^noreply@github\.com$", re.I)
TOOL_NAME = re.compile(
    r"\[bot\]|^(claude|copilot|github copilot|codex|cursor|cursor agent|dependabot|github actions)\b", re.I
)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True, encoding="utf-8").stdout


def is_tool(name: str, email: str) -> bool:
    return bool(TOOL_EMAIL.search(email) or TOOL_NAME.search(name.strip()))


def problem(author: tuple[str, str], committer: tuple[str, str], signoffs: list[str]) -> str | None:
    """Why this commit does not satisfy the policy, or None if it does."""
    if not signoffs:
        return "no Signed-off-by line"
    people = [m.groupdict() for s in signoffs if (m := SIGN_OFF.match(s))]
    if not people:
        return "malformed Signed-off-by line (expected: Name <email>)"
    people = [p for p in people if not is_tool(p["name"], p["email"])]
    if not people:
        return "signed off by a tool: only a person can certify the DCO"
    if is_tool(*author):
        return None  # a tool wrote it: the person who submits it signs off
    known = {author[1].lower(), committer[1].lower()}
    if not any(p["email"].lower() in known for p in people):
        return "the sign-off matches neither the author nor the committer"
    return None


def baseline(base: str) -> list[str] | None:
    """SHAs whose history is out of scope, read from the TARGET branch. None if it has no such file: not in force there."""
    try:
        text = git("show", f"{base}:{BASELINE}")
    except subprocess.CalledProcessError:
        return None
    shas = [line.split("#")[0].strip() for line in text.splitlines()]
    shas = [s for s in shas if s]
    if bad := [s for s in shas if not re.fullmatch(r"[0-9a-f]{40}", s)]:
        sys.exit(f"{BASELINE} on {base}: not a full commit SHA: {bad}")
    return shas


def exists(sha: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True).returncode == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="target branch, e.g. origin/main")
    ap.add_argument("--head", default="HEAD", help="last commit of the pull request")
    a = ap.parse_args(argv)
    for ref in (a.base, a.head):
        if not exists(ref):
            print(f"unknown commit: {ref}", file=sys.stderr)
            return 2

    old = baseline(a.base)
    # A SHA this clone does not have cannot be an ancestor of anything examined here.
    skip = [s for s in old or [] if exists(s)]
    commits = git("rev-list", "--reverse", "--no-merges", a.head, "--not", a.base, *skip).split()
    failures = []
    for sha in commits:
        fmt = "%an%x00%ae%x00%cn%x00%ce%x00%s%x00%(trailers:key=Signed-off-by,valueonly,unfold)"
        an, ae, cn, ce, subject, trailers = git("log", "-1", f"--format={fmt}", sha).split("\0")
        why = problem((an, ae), (cn, ce), [t for t in trailers.splitlines() if t.strip()])
        print(f"{'FAIL' if why else 'ok  '} {sha[:12]} {subject}{f'  -> {why}' if why else ''}")
        if why:
            failures.append(sha)

    total = len(git("rev-list", "--no-merges", a.head, "--not", a.base).split())
    print(
        f"\n{len(commits)} commit(s) checked, {total - len(commits)} out of scope (older than the policy), {len(failures)} without a valid sign-off."
    )
    if old is None:
        print(
            f"NOT ENFORCED: {a.base} has no {BASELINE}, so the policy is not in force there yet. This is not a pass of the policy."
        )
        return 0
    if failures:
        print(
            "\nSee CONTRIBUTING.md, 'DCO sign-off'. Sign off with `git commit -s`; for your own commits that nothing refers to\n"
            "yet, `git rebase --signoff <base>`. Never sign off for somebody else."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
