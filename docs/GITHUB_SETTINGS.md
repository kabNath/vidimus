# GitHub settings for a single-maintainer repository

These settings live on GitHub, not in the repository: **merging this file configures nothing.** The repository owner applies them. Checked on 24 December 2026 through the public API: `main` had no protection rule, there was no ruleset, and private vulnerability reporting was off.

Do the steps in this order. GitHub renames menus from time to time; the names of the options are what matters.

## 1. Private vulnerability reporting

*Settings → Advanced Security (or Code security) → Private vulnerability reporting → **Enable**.*

Do this **before** merging `SECURITY.md`, which sends reporters there. To check: signed out or from another account, *Security → Advisories* shows **Report a vulnerability**.

## 2. Merge strategy

*Settings → General → Pull Requests*:

- [x] Allow merge commits
- [ ] Allow squash merging
- [ ] Allow rebase merging
- [x] Always suggest updating pull request branches
- [ ] Automatically delete head branches (receipts and pins may cite commits on them)

## 3. Ruleset for `main`

*Settings → Rules → Rulesets → New ruleset → New branch ruleset.*

| Field | Value |
|---|---|
| Name | `main` |
| Enforcement status | **Active** |
| Bypass list | **empty** |
| Target branches | *Include default branch* |

Rules:

- [x] **Restrict deletions**
- [x] **Block force pushes**
- [x] **Require a pull request before merging**
  - Required approvals: **0**
  - [x] Require conversation resolution before merging
  - Allowed merge methods: **Merge** only
- [x] **Require status checks to pass**
  - [x] Require branches to be up to date before merging
  - Add **each** check of the list below; source: *GitHub Actions*
- [ ] Require linear history: **leave off**, it forbids merge commits
- [ ] Require signed commits: leave off, the existing commits of open branches are not signed

**Why 0 approvals.** GitHub does not let authors approve their own pull request. Requiring 1 would either block the only maintainer or push them to approve from a second account, which would be a fake review. With 0, the pull request states "not independently reviewed" and the other rules still apply. External pull requests can only be merged by someone with write access, that is, the maintainer. **When a second maintainer joins: set 1 approval, dismiss stale approvals, and require approval of the most recent push.**

### Required checks

<!-- required-checks: kept in step with the workflows by tests/test_governance.py -->
- `Lint & type-check`
- `Tests · Python 3.10 · ubuntu-latest`
- `Tests · Python 3.11 · ubuntu-latest`
- `Tests · Python 3.12 · ubuntu-latest`
- `Tests · Python 3.10 · windows-latest`
- `Tests · Python 3.11 · windows-latest`
- `Tests · Python 3.12 · windows-latest`
- `Tests · Python 3.10 · macos-15-intel`
- `Tests · Python 3.12 · macos-15-intel`
- `Tests · Python 3.11 · macos-26`
- `Build distribution`
- `DCO sign-off`
<!-- /required-checks -->

- **List them one by one.** `Build distribution` depends on the others, but it is *skipped* when one of them fails, and GitHub accepts a skipped job as a successful required check. On its own it would let a failure through.
- A check can be selected only after it has run once in the repository.
- Changing a runner or a Python version changes the name of its check: update this list and the ruleset together, or the old name stays "expected" for ever.
- If a runner never becomes available, the job is cancelled and the merge stays blocked. That is intended: re-run it. Do not remove the check.

## 4. Rulesets for release tags

Two rulesets (*New tag ruleset*, target pattern `v*`, **Active**), because a bypass applies to a whole ruleset:

| Name | Rules | Bypass list |
|---|---|---|
| `release tags: creation` | Restrict creations | *Repository admin* |
| `release tags: immutable` | Restrict updates, Restrict deletions, Block force pushes | **empty** |

## 5. Publication environments: keep them as they are

*Settings → Environments.* Do not relax any of this:

| Environment | Required reviewer | Administrator bypass | Deployment branches and tags |
|---|---|---|---|
| `pypi` | the maintainer | **off** | the tag of the release being published only (`v0.1.0a4` today) |
| `testpypi` | the maintainer | **off** | branch `main` only |

For a later release, replace the allowed tag; do not widen it to `v*`. Approving one's own deployment is a deliberate pause before an irreversible step, **not a second person's review**.

Publishing goes through `.github/workflows/release.yml` and Trusted Publishing only. No PyPI token should exist in the repository or on a laptop.

## 6. Check the result

1. `https://api.github.com/repos/kabNath/vidimus/rules/branches/main` lists the rules (it returned `[]` before).
2. On an open pull request, the merge button offers only *Create a merge commit*, and stays disabled until the twelve checks have passed.
3. `git push origin <any commit>:main` is refused.
