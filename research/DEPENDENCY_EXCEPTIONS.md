# Dependency exceptions of the research environment

The research code has its own environment, outside the package's dependencies: torch, transformers and the plotting
libraries are not dependencies of `vidimus-audit`. `pip-audit` was run on that environment on 31 Dec 2026, from a
`pip freeze` of it.

| package | version | advisory | fixed version | why it stays, and the compensating measure |
|---|---|---|---|---|
| pillow | 13.0.0 | CVE-2026-137940 (integer overflow in `ImageMath` division on mode-`I` images) | none published | pulled in only by matplotlib, which `research/posttrain/plots.py` uses to **write** PNG charts of our own metrics. The flaw is reached only through `PIL.ImageMath` expressions on attacker-chosen images; no research code imports `PIL` at all, and none reads an image. `research/tests/test_dependency_exceptions.py` fails if any code under `research/`, `src/` or `scripts/` imports `PIL` or names `ImageMath`, so the exception cannot silently stop holding |

**Review:** check again when Pillow publishes a fix, and upgrade then. The test stays in place until the advisory is
closed.

Earlier advisories on transformers 4.57.6 are closed by the upgrade to 5.27.1 made for the B8 v2 benchmark.
