# Infrastructure review, December 2026

Scope: GitHub Actions workflows, `Dockerfile` and `docker-compose.yml`. Nothing was pushed, tagged, published or released.

## 1. GitHub Actions

CI annotated every job with "Node.js 20 is deprecated ... forced to run on Node.js 24". Each action was moved to its
latest major. The evidence is the `runs.using` field of the action's `action.yml` at that tag, read from the public
GitHub API on 2026-12-28.

| Action | Before | After | `runs.using` at the new tag |
|---|---|---|---|
| `actions/checkout` | v4 | v7 | `node24` |
| `actions/setup-python` | v5 | v7 | `node24` |
| `actions/upload-artifact` | v4 | v7 | `node24` |
| `actions/download-artifact` | v4 | v8 | `node24` |
| `codecov/codecov-action` | v4 | v7 | `composite` (its inner `actions/github-script` is pinned at v8.0.0) |
| `pypa/gh-action-pypi-publish` | `release/v1` | unchanged | `composite` (the branch PyPA recommends; it uses `actions/setup-python` v6.2.0 internally, which is Node 24) |

The repository pins actions by major tag, not by SHA, so the new references are major tags too.

Inputs checked against each new `action.yml`:

- checkout: `fetch-depth`.
- setup-python: `python-version` and `cache`.
- upload-artifact: `name` and `path`.
- download-artifact: `name` and `path`.
- codecov-action: `fail_ci_if_error`. Its input `file` was removed in v5 in favour of `files`, so it was renamed.
  This is the only change besides the version numbers.

Breaking changes in the release notes, and why they do not apply here:

- checkout v7 refuses fork pull requests under `pull_request_target` and `workflow_run`. None is used here.
- download-artifact v8 fails on a digest mismatch, where it used to warn. That is stricter, and v7 and v8 artifacts
  are compatible.
- setup-python v7 removed `pip-install`, which is not used here.

`release.yml`: only the `uses:` lines changed. The `testpypi` and `pypi` environments, the job permissions
(`id-token: write`, `contents: write`), the `if:` conditions and the tag/version check are untouched (checked on the
diff). `dco.yml` keeps its job and its check. The required check names in `docs/GITHUB_SETTINGS.md` do not change.

Validation: YAML parses, `actionlint` 1.7.12 reports nothing, and `tests/test_governance.py` passes (18 tests).

Note on Python 3.10: it reached end-of-life in October 2026. The current `actions/python-versions` manifest still
carries 3.10.22, and the runner images preinstall it. If a future runner image drops it, the `3.10` jobs fail
whatever the action version. Changing the matrix renames required checks, which is the owner's decision.

## 2. Docker and compose

- `docker compose config -q` passes.
- hadolint reports only these warnings: unpinned apt/pip packages, non-numeric `USER`, and shell-form `HEALTHCHECK CMD`
  (a false positive).
- The runtime stage runs as the non-root user `vidimus` (uid 1001). The build tooling stays in the builder stage, and
  no secret is copied in.
- `python:3.12-slim` is not pinned by digest.
- **Compose restart loop (not changed):** the service runs `command: ["version"]`, which exits at once, together with
  `restart: unless-stopped`. `docker compose up` therefore restarts it forever, and its health check never means
  anything. Either use `restart: "no"` for a one-shot CLI container, or run a long-lived command such as `vidimus serve`
  once its authentication is settled. That decision belongs to the service-authentication workstream.

## 3. Not verified

- How the new action majors behave on GitHub runners, until CI runs. This includes the codecov upload, which may still
  need a token for this repository. `fail_ci_if_error: false` is unchanged.
- The release workflow cannot be exercised without a tag or a dispatch, and neither was done.
- No image was built and the compose service was not started.
