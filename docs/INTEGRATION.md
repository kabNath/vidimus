# Integrating this branch into Spec Conformance

Measured state at the time of writing, not a plan from memory. Every figure
below was read from the repositories.

## Where things stand

| | |
|---|---|
| Branch | `feat/run-manifest` at `5c6e75a`, 26 commits ahead of `origin/main` |
| `origin/main` | `41e45d5` |
| Pinned in `spec-conformance-agentic/requirements.txt` | `f031962` (merge of PR #1) |
| Is the pinned SHA still reachable? | **Yes** — from `origin/main`, from `release/0.1.0a4`, and from this branch |
| Library suite | 336 pass, including in a clean `[dev,otel]` install |
| Sidecar suite against this tree | 39 pass, from source and from the installed package |
| Golden canonical vectors | 6/6 exact, byte for byte and by SHA-256 |

Nothing here has been published. The sidecar still resolves `f031962`, which
is correct: an unpinned dependency is not an integration.

## A1 — what is still open

Two remote branches are not merged into `feat/run-manifest`:

| Branch | Commits not in this branch |
| --- | --- |
| `origin/fix/pypi-distribution-name` | 3 |
| `origin/release/0.1.0a4` | 4 |

`origin/chore/post-merge-followups` and `origin/merge/october-tree` are
already contained.

These merge **before** anything is published. Merging after publication means
a released version that the repository's own history does not describe.

## Order of operations

The order is forced by what each step depends on, not by preference.

1. **Merge the two open branches into `main`.** Merge commits, source branches
   preserved. After each, verify the pinned SHA is still an ancestor of `main`
   — `git merge-base --is-ancestor f031962 main` — because a rebase or a
   force-push anywhere in the chain would strand the sidecar on a commit that
   no longer exists in the published history.

2. **Merge `feat/run-manifest` into `main`.** 26 commits. The suites above are
   the gate; re-run them on the merge result rather than trusting the branch's
   own run, because a merge can break what neither side broke.

3. **Re-run the clean-install check on the merged tree.** A fresh virtualenv,
   `pip install '.[dev,otel]'`, then the library suite. Import-time breakage
   from a merge does not show up in a development checkout that already has
   everything on `sys.path`.

4. **Decide the version.** The new public surface — `vidimus.metrics`,
   `vidimus.service`, `vidimus.observability`, `vidimus.optimize`,
   `vidimus.federate` — is additive. Nothing was removed, no schema changed,
   the canonical form and the golden vectors are untouched, and the sidecar's
   39 tests pass unchanged. That is a minor version, not a breaking one.

5. **Publish, if and when you decide to.** Not covered here: this document
   stops at the point where a human decides to make something public.

6. **Pin the new SHA in Spec Conformance.** One line in `requirements.txt`,
   with the same comment convention already there (commit, version, what it
   merged). Then run the sidecar suite against the newly pinned commit — not
   against a local checkout — so the pin is verified as a pin.

## What changes for the sidecar

Nothing it must do. The additions are available, not required:

- `vidimus.service.create_app` and `build_envelope` are the factory the
  sidecar's own `main.py` can adopt, replacing its hand-rolled auth dependency
  and response assembly. Today the sidecar has its own; two copies of a
  signing path is how a key ends up handled two different ways, so adopting
  the factory is the point of having written it. This is a refactor of
  `vidimus-svc`, in that repository, and it is not required for the pin.
- `vidimus.observability.secure_otlp_receiver` replaces a direct
  `OTLPHttpReceiver` wherever one is exposed. If the sidecar does not expose
  OTLP ingestion, this does not apply to it.
- `vidimus.metrics.calibrate` is a drop-in for anywhere the sidecar builds a
  `CalibratedMetric` by hand, and it adds the diagnostics — small n, wide
  interval, unseeded bootstrap, low judge agreement.

## What this document does not establish

That the integration is safe to perform. It records what was measured and the
order the dependencies impose. The decision to merge, to publish and to pin is
a human one, and each step above changes something other people depend on.
