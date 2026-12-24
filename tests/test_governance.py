"""The written policy, the Makefile, the workflows and the DCO check must say the same thing."""

from __future__ import annotations

import importlib.util
import itertools
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
CI = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
DCO = yaml.safe_load((ROOT / ".github/workflows/dco.yml").read_text(encoding="utf-8"))

_spec = importlib.util.spec_from_file_location("check_dco", ROOT / "scripts" / "check_dco.py")
assert _spec and _spec.loader
check_dco = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_dco)


# --- identity ------------------------------------------------------------------------------------


def test_no_reference_to_channels_the_project_does_not_have() -> None:
    # Split so that this file does not match itself.
    banned = re.compile(
        r"vidimus\." r"ai\b|vidimus" r"-ai\b|discord\." r"gg|HALL-OF" r"-FAME", re.I
    )
    skip = {".git", ".venv", "venv", "node_modules", "dist", "build", "htmlcov"}
    skip |= {".mypy_cache", ".ruff_cache", ".pytest_cache"}
    suffixes = {".md", ".py", ".toml", ".yml", ".yaml", ".html", ".mjs", ".sol", ".txt", ".json"}
    found = [
        f"{p.relative_to(ROOT)}:{n}"
        for p in ROOT.rglob("*")
        if p.suffix in suffixes and not skip & set(p.relative_to(ROOT).parts) and p.is_file()
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
        if banned.search(line)
    ]
    assert found == []


# --- CI matrix, required checks, make check ------------------------------------------------------


def _matrix() -> set[tuple[str, str]]:
    m = CI["jobs"]["test"]["strategy"]["matrix"]
    full = set(itertools.product(m["os"], m["python-version"]))
    return full | {(i["os"], i["python-version"]) for i in m["include"]}


def test_the_ci_matrix_is_complete() -> None:
    three = ("3.10", "3.11", "3.12")
    assert _matrix() == {
        *(("ubuntu-latest", v) for v in three),
        *(("windows-latest", v) for v in three),
        ("macos-15-intel", "3.10"),
        ("macos-15-intel", "3.12"),
        ("macos-26", "3.11"),
    }
    assert CI["jobs"]["build"]["needs"] == ["lint", "test"]
    assert not any("continue-on-error" in str(job) for job in CI["jobs"].values())


def test_documented_required_checks_are_the_jobs_that_exist() -> None:
    doc = (ROOT / "docs/GITHUB_SETTINGS.md").read_text(encoding="utf-8")
    block = doc.split("<!-- required-checks:")[1].split("<!-- /required-checks -->")[0]
    listed = re.findall(r"^- `(.+)`$", block, re.M)
    jobs = {CI["jobs"]["lint"]["name"], CI["jobs"]["build"]["name"], DCO["jobs"]["dco"]["name"]}
    jobs |= {f"Tests · Python {v} · {o}" for o, v in _matrix()}
    assert sorted(listed) == sorted(jobs)


def test_make_check_runs_every_check_of_ci() -> None:
    make = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = re.search(r"^check: (.+)$", make, re.M)
    assert targets
    recipes = {}
    for name in targets.group(1).split():
        recipe = re.search(rf"^{name}:\n((?:\t.*\n?)+)", make, re.M)
        assert recipe, name
        recipes[name] = recipe.group(1).replace("$(PYTHON) -m ", "")
    local = "\n".join(recipes.values())

    setup = ("python -m pip install", "pip install")
    steps = [s for job in CI["jobs"].values() for s in job["steps"] if "run" in s]
    commands = [
        line.strip().replace("python -m ", "", 1)
        for s in steps
        for line in s["run"].splitlines()
        if line.strip() and not line.strip().startswith(setup)
    ]
    assert {c.split()[0] for c in commands} == {"ruff", "mypy", "node", "pytest", "build", "twine"}
    for c in commands:
        # The package is built in a temporary directory locally, and checked more strictly.
        want = {"build": "build --outdir", "twine check dist/*": "twine check --strict"}.get(c, c)
        assert want in local, f"CI runs {c!r}; make check does not"


# --- DCO -----------------------------------------------------------------------------------------

ANN = ("Ann", "ann@example.org")
TOOL = ("Claude (local work)", "claude@local")


@pytest.mark.parametrize(
    ("author", "committer", "signoffs", "expected"),
    [
        (ANN, ANN, ["Ann <ann@example.org>"], None),
        (ANN, ANN, ["Ann <ANN@example.org>"], None),
        (("Bob", "bob@example.org"), ANN, ["Ann <ann@example.org>"], None),
        (TOOL, TOOL, ["Ann <ann@example.org>"], None),
        (ANN, ANN, [], "no Signed-off-by"),
        (ANN, ANN, ["Ann"], "malformed"),
        (ANN, ANN, ["Eve <eve@example.org>"], "matches neither"),
        (ANN, ANN, ["Claude <noreply@anthropic.com>"], "only a person"),
        (TOOL, TOOL, ["Claude (local work) <claude@local>"], "only a person"),
        (
            ANN,
            ANN,
            ["dependabot[bot] <1+dependabot[bot]@users.noreply.github.com>"],
            "only a person",
        ),
    ],
)
def test_sign_off_rules(author, committer, signoffs, expected) -> None:
    got = check_dco.problem(author, committer, signoffs)
    assert (got is None) if expected is None else (got and expected in got)


def test_baseline_is_full_shas() -> None:
    lines = (ROOT / check_dco.BASELINE).read_text(encoding="utf-8").splitlines()
    shas = [s for line in lines if (s := line.split("#")[0].strip())]
    assert len(shas) == 2 and all(re.fullmatch(r"[0-9a-f]{40}", s) for s in shas)


class Repo:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.config = path.parent / f"{path.name}.gitconfig"  # empty: not the developer's own
        self.config.touch()
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str) -> str:
        env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
            "GIT_CONFIG_GLOBAL": str(self.config),
            "GIT_CONFIG_NOSYSTEM": "1",
            **{f"GIT_{r}_NAME": ANN[0] for r in ("AUTHOR", "COMMITTER")},
            **{f"GIT_{r}_EMAIL": ANN[1] for r in ("AUTHOR", "COMMITTER")},
        }
        return subprocess.run(
            ["git", *args], cwd=self.path, env=env, check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit(self, message: str, *flags: str) -> str:
        self.git("commit", "-q", "--allow-empty", "-m", message, *flags)
        return self.git("rev-parse", "HEAD")

    def set_baseline(self, *shas: str) -> None:
        f = self.path / check_dco.BASELINE
        f.parent.mkdir(exist_ok=True)
        f.write_text("# policy\n" + "".join(f"{s}  # note\n" for s in shas), encoding="utf-8")
        self.git("add", ".")
        self.commit("baseline", "-s")


@pytest.fixture
def repo(tmp_path, monkeypatch) -> Repo:
    monkeypatch.chdir(tmp_path)
    for k in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(k)
    return Repo(tmp_path)


def _run() -> int:
    return check_dco.main(["--base", "main", "--head", "work"])


def test_check_before_and_after_adoption(repo, capsys) -> None:
    root = repo.commit("old history")
    repo.git("switch", "-q", "-c", "work")
    before = repo.commit("existed at adoption")
    assert _run() == 0
    assert "NOT ENFORCED" in capsys.readouterr().out  # said, not passed off as compliance

    repo.git("switch", "-q", "main")
    repo.set_baseline(root, before, "0" * 40)  # an unknown SHA exempts nothing
    repo.git("switch", "-q", "work")
    assert _run() == 0
    assert "0 commit(s) checked, 1 out of scope" in capsys.readouterr().out

    repo.commit("new, signed off", "-s")
    repo.git("merge", "-q", "--no-ff", "-m", "Merge main", "main")  # merge commits are not checked
    assert _run() == 0
    bad = repo.commit("new, not signed off")
    assert _run() == 1
    assert f"FAIL {bad[:12]}" in capsys.readouterr().out


def test_a_pull_request_cannot_exempt_itself(repo) -> None:
    repo.set_baseline(repo.commit("old history"))
    repo.git("switch", "-q", "-c", "work")
    repo.set_baseline(repo.commit("not signed off"))
    assert _run() == 1


def test_unknown_ref_is_an_error(repo) -> None:
    repo.commit("only main")
    assert _run() == 2
