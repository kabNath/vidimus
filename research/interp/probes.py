"""Linear probing of the residual stream, with the controls that matter.

A linear probe answers one question: can a linear map read property P off the
activations at layer L? It does NOT answer whether the model uses P. That
distinction is the whole reason ablation.py and patching.py exist.

Three failure modes this module is built to catch:

1. CAPACITY. A linear probe can separate ANY labelling of n points in d
   dimensions when n <= d + 1 (Cover, 1965). With d = 768 and 200 examples,
   100% probe accuracy is the null result, not evidence. Every probe here
   reports n and d, and `separability_warning` fires when n <= d + 1.

2. LABEL LEAKAGE THROUGH THE PROBE. The only reliable check is to refit the
   identical probe on shuffled labels. If the shuffled probe also scores high,
   the pipeline is memorising, not reading. Controls are not optional here:
   `probe_layer` always runs them.

3. ATTRIBUTING TO TRAINING WHAT BELONGS TO ARCHITECTURE. Random projections of
   token identity are often very decodable. A probe on a randomly initialised
   model of the same shape separates "the model learned this" from "a linear
   map over any projection of these inputs reads this".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


# A permutation test's smallest attainable p-value is 1/(B+1). Across L layers
# Holm's strictest threshold is alpha/L, so the test can only ever reject when
#
#     1/(B+1) <= alpha/L      i.e.      B >= L/alpha - 1
#
# At alpha=0.05 over 12 layers that is B >= 239. With B=20 the smallest
# possible p is 0.0476 against a first threshold of 0.00417: NO DISCOVERY IS
# POSSIBLE, however strong the signal, and the sweep would report "nothing
# significant" for a reason that has nothing to do with the data. 999 is the
# conventional choice and leaves 4.2x head-room at L=12.
DEFAULT_PERMUTATIONS = 999


def required_permutations(n_tests: int, alpha: float = 0.05) -> int:
    """Smallest B whose p-value grid can clear Holm's strictest threshold."""
    if n_tests < 1:
        raise ValueError("n_tests must be >= 1")
    return math.ceil(n_tests / alpha) - 1


def resolution_check(n_permutations: int, n_tests: int,
                     alpha: float = 0.05) -> dict:
    """Can this many permutations reject anything at all?

    Returned rather than raised: a caller running a deliberately cheap probe
    should see the limitation in the receipt, not have the run refused. The
    sweep promotes it to the front of the summary so it cannot be missed.
    """
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")
    p_min = 1 / (n_permutations + 1)
    strictest = alpha / n_tests
    need = required_permutations(n_tests, alpha)
    ok = p_min <= strictest
    return {
        "permutations": n_permutations,
        "smallest_attainable_p": p_min,
        "strictest_holm_threshold": strictest,
        "n_tests": n_tests,
        "sufficient": ok,
        "required_permutations": need,
        "note": ("" if ok else
                 f"RESOLUTION TOO COARSE: with {n_permutations} permutations "
                 f"the smallest attainable p is {p_min:.6f}, above Holm's "
                 f"strictest threshold {strictest:.6f} for {n_tests} tests. "
                 f"No layer can be reported significant however strong the "
                 f"signal, so a negative result here says nothing about the "
                 f"data. Use at least {need} permutations."),
    }



# ---------------------------------------------------------------------------
# Activation collection
# ---------------------------------------------------------------------------
class ActivationCollector:
    """Capture module outputs by forward hook.

    Hooks are registered on exit from the context manager, so a collector can
    never leave a model instrumented: an exception inside the block still
    removes every hook.
    """

    def __init__(self, model: nn.Module, modules: dict[str, nn.Module]):
        self.model = model
        self.modules = modules
        self.activations: dict[str, torch.Tensor] = {}
        self._handles: list = []

    def _make_hook(self, name: str):
        def hook(_mod, _inp, out):
            # MultiheadAttention returns (output, weights); take the output.
            t = out[0] if isinstance(out, tuple) else out
            self.activations[name] = t.detach()
        return hook

    def __enter__(self):
        for name, mod in self.modules.items():
            self._handles.append(mod.register_forward_hook(self._make_hook(name)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False


def residual_stream_modules(model: nn.Module) -> dict[str, nn.Module]:
    """The blocks whose outputs are the residual stream, in depth order.

    Block.forward returns `x + mlp(ln2(x))`, so a block's output IS the
    residual stream after that block. Hooking the block, not its submodules,
    is what makes layer index mean depth.
    """
    blocks = getattr(model, "blocks", None)
    if blocks is None:
        raise AttributeError(
            "model has no `blocks`; this probe assumes the TinyGPT layout "
            "(ModuleList of Blocks). Pass modules explicitly for another model."
        )
    return {f"block{i}": b for i, b in enumerate(blocks)}


def collect_residual_stream(model, token_ids, *, layers=None, pool="last",
                            batch_size=8) -> dict[str, torch.Tensor]:
    """Residual-stream activations for each example, pooled over positions.

    pool:
      "last"  the final non-padded position -- what an autoregressive model
              conditions its next token on, so the natural read-out point.
      "mean"  mean over positions. Mixes information across the sequence; use
              it only when the property is about the sequence as a whole.

    token_ids: (N, T) long tensor, already padded. Padding is assumed to be
    trailing zeros; with pool="last" the last non-zero position is used, which
    is wrong if token 0 is a real token in the vocabulary -- the caller is
    responsible for a padding id that is not a content token.
    """
    if pool not in ("last", "mean"):
        raise ValueError(f"pool must be 'last' or 'mean', got {pool!r}")
    mods = residual_stream_modules(model)
    if layers is not None:
        keep = {f"block{i}" for i in layers}
        missing = keep - set(mods)
        if missing:
            raise ValueError(f"no such layers: {sorted(missing)}")
        mods = {k: v for k, v in mods.items() if k in keep}

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    out: dict[str, list[torch.Tensor]] = {k: [] for k in mods}
    try:
        with torch.no_grad():
            for start in range(0, len(token_ids), batch_size):
                batch = token_ids[start:start + batch_size].to(device)
                with ActivationCollector(model, mods) as col:
                    model.logits(batch)
                for name, act in col.activations.items():
                    if pool == "mean":
                        nonpad = (batch != 0).unsqueeze(-1).to(act.dtype)
                        denom = nonpad.sum(dim=1).clamp(min=1)
                        out[name].append((act * nonpad).sum(dim=1) / denom)
                    else:
                        lengths = (batch != 0).sum(dim=1).clamp(min=1) - 1
                        idx = lengths.view(-1, 1, 1).expand(-1, 1, act.shape[-1])
                        out[name].append(act.gather(1, idx).squeeze(1))
    finally:
        if was_training:
            model.train()
    return {k: torch.cat(v).float().cpu() for k, v in out.items()}


# ---------------------------------------------------------------------------
# The probe itself
# ---------------------------------------------------------------------------
def separability_warning(n: int, d: int) -> str | None:
    """Cover's theorem: n points in general position in d dimensions are
    linearly separable under any labelling when n <= d + 1. In that regime a
    perfect probe score carries no information about the representation."""
    if n <= d + 1:
        return (f"n={n} <= d+1={d + 1}: ANY labelling of these activations is "
                f"linearly separable, so probe accuracy is uninformative. The "
                f"shuffled-label control is the only reading that means "
                f"anything here. Collect more examples or reduce d.")
    if n < 10 * d:
        return (f"n={n} < 10*d={10 * d}: few examples per dimension; the probe "
                f"can fit noise. Read the gap to the shuffled control, not the "
                f"absolute score.")
    return None


def _fit_logistic(x_tr, y_tr, x_te, y_te, *, n_classes, weight_decay, steps,
                  lr, seed) -> tuple[float, float]:
    """Multinomial logistic regression by full-batch gradient descent.

    Deliberately plain: a strong probe would conflate "the property is present"
    with "a flexible model can find it". Linear is the point.
    """
    g = torch.Generator().manual_seed(seed)
    w = torch.zeros(x_tr.shape[1], n_classes)
    nn.init.normal_(w, std=0.01, generator=g)
    w.requires_grad_(True)
    b = torch.zeros(n_classes, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x_tr @ w + b, y_tr)
        loss = loss + weight_decay * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        tr = (( x_tr @ w + b).argmax(1) == y_tr).float().mean().item()
        te = (( x_te @ w + b).argmax(1) == y_te).float().mean().item()
    return tr, te


@dataclass
class ProbeResult:
    layer: str
    n_train: int
    n_test: int
    d: int
    n_classes: int
    majority_class_rate: float
    train_accuracy: float
    test_accuracy: float
    shuffled_test_accuracy: float
    random_model_test_accuracy: float | None
    capacity_warning: str | None
    verdict: str
    measured: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def probe_layer(acts: torch.Tensor, labels: torch.Tensor, *,
                layer: str = "?", test_fraction: float = 0.3,
                weight_decay: float = 1e-3, steps: int = 200, seed: int = 0,
                random_model_acts: torch.Tensor | None = None,
                shuffle_repeats: int = DEFAULT_PERMUTATIONS,
                project_dim: int | None = None) -> ProbeResult:
    """Fit a linear probe and its controls on one layer's activations.

    The controls run with the identical pipeline -- same split, same solver,
    same regularisation -- because a control that differs in any of those
    measures the difference instead of the effect.
    """
    if acts.shape[0] != labels.shape[0]:
        raise ValueError(f"{acts.shape[0]} activations vs {labels.shape[0]} labels")
    n, d = acts.shape
    n_classes = int(labels.max().item()) + 1
    if n_classes < 2:
        raise ValueError("probing needs at least two classes")

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_test = max(1, int(round(n * test_fraction)))
    te_idx, tr_idx = perm[:n_test], perm[n_test:]
    if len(tr_idx) < n_classes:
        raise ValueError(f"only {len(tr_idx)} training examples for {n_classes} classes")

    # Standardise on TRAIN statistics only. Fitting the scaler on all the data
    # leaks test information into the probe -- a small leak, but it is exactly
    # the kind that makes a control look clean.
    mu, sd = acts[tr_idx].mean(0), acts[tr_idx].std(0).clamp(min=1e-6)
    z = (acts - mu) / sd

    # Optional projection. The capacity bound is on n against d, so reducing d
    # clears it without more labelling: at d=768 a 395-example probe is inside
    # the regime where any labelling separates, and 1,100 examples would be
    # needed to escape it by sample size alone. The basis is fitted on the
    # TRAINING split only -- fitting it on all the activations would leak the
    # test set into the probe, the same error the scaler avoids, and it would
    # do so in a way the shuffled control cannot detect.
    projection = None
    if project_dim is not None:
        if project_dim < 1:
            raise ValueError(f"project_dim must be >= 1, got {project_dim}")
        if project_dim >= z.shape[1]:
            raise ValueError(
                f"project_dim={project_dim} does not reduce d={z.shape[1]}; "
                f"a projection that keeps every direction clears nothing.")
        xt = z[tr_idx]
        # Economy SVD of the TRAIN block only.
        _, svals, v = torch.linalg.svd(xt - xt.mean(0), full_matrices=False)
        basis = v[:project_dim].T
        kept = float((svals[:project_dim] ** 2).sum()
                     / (svals ** 2).sum().clamp(min=1e-12))
        z = z @ basis
        projection = {"method": "PCA (SVD) fitted on the training split only",
                      "from_dim": int(basis.shape[0]),
                      "to_dim": int(project_dim),
                      "variance_retained": round(kept, 4)}
        d = project_dim
    x_tr, y_tr = z[tr_idx], labels[tr_idx]
    x_te, y_te = z[te_idx], labels[te_idx]

    train_acc, test_acc = _fit_logistic(
        x_tr, y_tr, x_te, y_te, n_classes=n_classes,
        weight_decay=weight_decay, steps=steps, lr=0.0, seed=seed)

    # Control 1: a PERMUTATION TEST, not a fixed margin.
    #
    # The first version compared the probe's accuracy to the mean of five
    # shuffled refits and called a gap above 0.05 informative. That threshold
    # has no standard error behind it: at n_test=118 the standard error of an
    # accuracy near 0.5 is about 0.046, so a 0.11 margin is roughly two of
    # them -- and a test on PURE NOISE at d=64 produced exactly that, 0.593
    # against 0.483, and was reported as DECODABLE. The null distribution has
    # to come from the permutations themselves.
    #
    # 20 permutations is the floor for a one-sided p below 0.05: the smallest
    # attainable p is 1/(B+1), so five repeats could never reach it however
    # clean the signal.
    shuffled = []
    for r in range(shuffle_repeats):
        gs = torch.Generator().manual_seed(seed + 1000 + r)
        y_shuf = labels[torch.randperm(n, generator=gs)]
        _, s_te = _fit_logistic(
            x_tr, y_shuf[tr_idx], x_te, y_shuf[te_idx], n_classes=n_classes,
            weight_decay=weight_decay, steps=steps, lr=0.0, seed=seed)
        shuffled.append(s_te)
    shuf_acc = sum(shuffled) / len(shuffled)
    # One-sided permutation p-value with the observed statistic included in
    # the null, which keeps it valid (Phipson & Smyth 2010): omitting it can
    # report p=0, which no finite permutation test can support.
    n_ge = sum(1 for v in shuffled if v >= test_acc)
    perm_p = (1 + n_ge) / (1 + len(shuffled))
    perm_floor = 1 / (1 + len(shuffled))

    # Control 2: the same probe on an untrained model of the same shape.
    rand_acc = None
    if random_model_acts is not None:
        rmu = random_model_acts[tr_idx].mean(0)
        rsd = random_model_acts[tr_idx].std(0).clamp(min=1e-6)
        rz = (random_model_acts - rmu) / rsd
        _, rand_acc = _fit_logistic(
            rz[tr_idx], y_tr, rz[te_idx], y_te, n_classes=n_classes,
            weight_decay=weight_decay, steps=steps, lr=0.0, seed=seed)

    counts = torch.bincount(labels, minlength=n_classes).float()
    majority = (counts.max() / counts.sum()).item()

    warning = separability_warning(len(tr_idx), d)
    if projection is not None:
        proj_note = (f"projected {projection['from_dim']} -> {projection['to_dim']} "
                   f"dimensions, retaining {projection['variance_retained']:.1%} "
                   f"of the training variance; the probe now reads a subspace, "
                     f"so a negative result means the property is not in THAT "
                     f"subspace, which is weaker than not in the representation")
        warning = f"{warning} {proj_note}" if warning else proj_note
    margin_shuffle = test_acc - shuf_acc
    margin_majority = test_acc - majority

    # Capacity dominates every other reading. In the n <= d+1 regime a probe
    # separates ANY labelling, so a margin over the controls is not evidence
    # about the representation -- the first real run on a 51-example set at
    # d=128 scored 1.000 on every layer AND 1.000 on an untrained model, and
    # the verdict still said DECODABLE because the warning was advisory. A
    # warning a verdict can ignore is not a guard.
    separable = len(tr_idx) <= d + 1
    if separable:
        verdict = (
            f"INCONCLUSIVE (capacity): n_train={len(tr_idx)} <= d+1={d + 1}, so a "
            f"linear probe separates any labelling of these activations. "
            f"test={test_acc:.3f} is what this pipeline reaches on noise too "
            f"(shuffled {shuf_acc:.3f}"
            + (f", untrained model {rand_acc:.3f}" if rand_acc is not None else "")
            + f"). No claim about the representation follows. Collect more than "
              f"{d + 1} training examples or reduce d before reading this layer.")
    elif margin_majority <= 0:
        verdict = ("NOT DECODABLE: the probe does not beat always answering the "
                   "majority class. Nothing is read off this layer.")
    elif perm_p > 0.05:
        verdict = (f"UNINFORMATIVE: probe {test_acc:.3f} against a shuffled-label "
                   f"null of {shuf_acc:.3f} over {len(shuffled)} permutations, "
                   f"one-sided p={perm_p:.3f}. The score is within what this "
                   f"pipeline reaches on permuted labels, so it is probe "
                   f"capacity, not representation."
                   + (f" (The smallest p attainable with {len(shuffled)} "
                      f"permutations is {perm_floor:.3f}.)"
                      if perm_p <= perm_floor * 2 else ""))
    elif rand_acc is not None and test_acc - rand_acc <= 0.05:
        verdict = (f"NOT ATTRIBUTABLE TO TRAINING: {test_acc:.3f} on the trained "
                   f"model vs {rand_acc:.3f} on an untrained one of the same "
                   f"shape. A linear map reads this off a random projection of "
                   f"the inputs too.")
    else:
        verdict = (f"DECODABLE: {test_acc:.3f} vs {shuf_acc:.3f} shuffled "
                   f"(permutation p={perm_p:.3f}, {len(shuffled)} draws), "
                   f"{majority:.3f} majority"
                   + (f", {rand_acc:.3f} untrained" if rand_acc is not None else "")
                   + ". The property is linearly present in this layer. This "
                     "says nothing about whether the model USES it -- see "
                     "ablation and patching.")

    return ProbeResult(
        layer=layer, n_train=len(tr_idx), n_test=len(te_idx), d=d,
        n_classes=n_classes, majority_class_rate=majority,
        train_accuracy=train_acc, test_accuracy=test_acc,
        shuffled_test_accuracy=shuf_acc, random_model_test_accuracy=rand_acc,
        capacity_warning=warning, verdict=verdict,
        measured={"projection": projection,
                  "permutation_p": perm_p,
                  "permutations": len(shuffled),
                  "smallest_attainable_p": perm_floor,
                  "permutation_grid": f"p is a multiple of 1/{len(shuffled) + 1}",
                  "margin_over_shuffled": margin_shuffle,
                  "margin_over_majority": margin_majority,
                  "shuffled_runs": shuffled,
                  "train_test_gap": train_acc - test_acc,
                  "class_counts": counts.tolist()})


def probe_sweep(model, token_ids, labels, *, random_model=None, pool="last",
                project_dim: int | None = None, **kw) -> dict:
    """Probe every layer and report the depth profile.

    The profile is the interesting object: a property that becomes decodable
    at a particular depth and stays decodable is a different claim from one
    decodable at the embedding already.
    """
    acts = collect_residual_stream(model, token_ids, pool=pool)
    rand_acts = (collect_residual_stream(random_model, token_ids, pool=pool)
                 if random_model is not None else {})
    results = []
    for name in sorted(acts, key=lambda s: int(s.removeprefix("block"))):
        results.append(probe_layer(
            acts[name], labels, layer=name, project_dim=project_dim,
            random_model_acts=rand_acts.get(name), **kw).to_dict())

    # HOLM ACROSS THE LAYERS. Each layer's permutation test is valid on its
    # own -- measured on pure noise it called 1 of 12 trials decodable, with
    # p-values spread over [0,1], which is the nominal rate. But a 12-layer
    # sweep runs twelve of them, so at alpha=0.05 roughly one layer per sweep
    # comes back "decodable" from noise alone. Correcting the family is the
    # difference between a depth profile and a lottery.
    alpha = 0.05
    tested = [r for r in results if r["measured"].get("permutation_p") is not None]
    n_perm = (tested[0]["measured"]["permutations"] if tested
              else kw.get("shuffle_repeats", DEFAULT_PERMUTATIONS))
    resolution = resolution_check(n_perm, max(1, len(tested)), alpha)
    order = sorted(range(len(tested)),
                   key=lambda i: tested[i]["measured"]["permutation_p"])
    m = len(tested)
    still = True
    for rank, idx in enumerate(order):
        thr = alpha / (m - rank)
        tested[idx]["measured"]["holm_threshold"] = round(thr, 6)
        p_i = tested[idx]["measured"]["permutation_p"]
        if still and p_i <= thr and tested[idx]["verdict"].startswith("DECODABLE"):
            tested[idx]["measured"]["significant_holm"] = True
        else:
            still = False
            tested[idx]["measured"]["significant_holm"] = False
            if tested[idx]["verdict"].startswith("DECODABLE"):
                tested[idx]["verdict"] = (
                    f"NOT SIGNIFICANT AFTER CORRECTION: permutation "
                    f"p={p_i:.3f} does not clear the Holm threshold "
                    f"{thr:.4f} for {m} layers tested. The uncorrected "
                    f"verdict was DECODABLE; across a sweep that is what "
                    f"noise produces about once per {int(1/alpha)} layers.")

    informative = [r for r in results if r["verdict"].startswith("DECODABLE")]
    inconclusive = [r for r in results if r["verdict"].startswith("INCONCLUSIVE")]
    balance = results[0]["measured"]["class_counts"] if results else []
    skew = (max(balance) / sum(balance)) if balance else 0.0
    return {
        "layers": results,
        "pool": pool,
        "n_examples": len(token_ids),
        "inconclusive_layers": [r["layer"] for r in inconclusive],
        "layers_tested": m,
        "holm_alpha": alpha,
        "resolution": resolution,
        "class_counts": balance,
        "class_skew": skew,
        "decodable_layers": [r["layer"] for r in informative],
        "best_layer": (max(informative, key=lambda r: r["test_accuracy"])["layer"]
                       if informative else None),
        "summary": (
            resolution["note"] + " "
            if not resolution["sufficient"] else "") + (
            f"INCONCLUSIVE: {len(inconclusive)}/{len(results)} layers are in the "
            f"n <= d+1 regime where any labelling separates. This run measured "
            f"probe capacity, not the representation. More examples are needed "
            f"before any layer can be read."
            if len(inconclusive) == len(results) and results else
            f"{len(informative)}/{len(results)} layers carry the property "
            f"linearly above both controls"
            + (f"; {len(inconclusive)} inconclusive on capacity" if inconclusive else "")
            + (f". Classes are skewed {skew:.0%} to the majority, so read the "
               f"margin over majority, not the accuracy." if skew > 0.7 else ".")
            if informative else
            "NO layer carries the property above its controls. Either the "
            "model does not represent it, or the probe lacks the examples to "
            "show it -- check capacity_warning on each layer before reading "
            "this as a negative result."),
    }
