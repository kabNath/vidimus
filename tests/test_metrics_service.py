"""A6 -- the metrics and service surfaces.

The tests assert the refusals, because the refusals are what make the modules
worth having: anyone can average two intervals, and the result is wrong.
"""

import pytest

from vidimus.metrics import (
    AGREEMENT_FLOOR,
    agreement,
    calibrate,
    combine,
    compare,
    compare_many,
    minimum_n_for_width,
)
from vidimus.service import ServiceConfig, build_envelope, require_token, service_info


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def test_a_metric_needs_its_per_item_samples():
    with pytest.raises(ValueError, match="not a point estimate"):
        calibrate("x", [], method="heuristic")


def test_a_judge_metric_must_name_its_judges():
    """A judge metric without its judges cannot be reproduced or audited."""
    with pytest.raises(ValueError, match="must name its judges"):
        calibrate("x", [1, 0, 1], method="llm_judge")


def test_small_n_and_wide_intervals_are_flagged():
    _m, d = calibrate("r", [1, 0, 1, 0, 1], method="heuristic", seed=0)
    assert d["reliable"] is False
    assert any("n=5 is small" in c for c in d["caveats"])
    assert any("interval spans" in c for c in d["caveats"])


def test_an_unseeded_bootstrap_is_flagged_as_irreproducible():
    _, d = calibrate("r", [1, 0] * 60, method="heuristic")
    assert any("not reproducible" in c for c in d["caveats"])


def test_low_judge_agreement_says_it_measures_the_judges():
    ratings = [[2, 1], [1, 2], [2, 1], [1, 2], [2, 1], [1, 2]]  # near-total disagreement
    m, d = calibrate(
        "j", [1, 0] * 30, method="llm_judge", judges=["a", "b"], judge_ratings=ratings, seed=0
    )
    assert m.judge_agreement is not None
    assert m.judge_agreement < AGREEMENT_FLOOR
    assert any("measures the judges" in c for c in d["caveats"])


def test_agreement_reports_which_coefficient_it_used():
    """A kappa and an alpha on the same data are not interchangeable."""
    two = agreement([1, 0, 1, 1, 0], other=[1, 0, 1, 0, 0])
    assert two["coefficient"] == "cohens_kappa"
    many = agreement([[2, 1], [3, 0], [1, 2]])
    assert many["coefficient"] == "fleiss_kappa"
    ordinal = agreement([[1, 2], [2, 3], [3, 3]], level="ordinal")
    assert ordinal["coefficient"] == "krippendorff_alpha"


def test_agreement_refuses_empty_ratings():
    with pytest.raises(ValueError, match="no ratings"):
        agreement([])


def test_overlapping_intervals_are_neither_a_tie_nor_a_difference():
    a, _ = calibrate("a", [1, 0] * 50, method="heuristic", seed=1)
    b, _ = calibrate("b", [1] * 55 + [0] * 45, method="heuristic", seed=1)
    c = compare(a, b)
    assert c.separated is False
    assert "cannot separate" in c.verdict
    assert "not a tie and not a difference" in c.verdict


def test_paired_comparison_is_more_sensitive_than_intervals():
    sa = [1, 0] * 50
    sb = [1] * 60 + [0] * 40
    a, _ = calibrate("a", sa, method="heuristic", seed=1)
    b, _ = calibrate("b", sb, method="heuristic", seed=1)
    unpaired = compare(a, b)
    paired = compare(a, b, a_samples=sa, b_samples=sb)
    assert paired.paired is True and paired.p_value is not None
    assert unpaired.paired is False and unpaired.p_value is None


def test_identical_samples_test_nothing():
    s = [1, 0, 1, 1] * 25
    a, _ = calibrate("a", s, method="heuristic", seed=1)
    b, _ = calibrate("b", list(s), method="heuristic", seed=1)
    c = compare(a, b, a_samples=s, b_samples=list(s))
    assert c.p_value == 1.0
    assert "agree on every item" in c.verdict


def test_combine_refuses_to_work_from_intervals():
    """Averaging bounds is wrong in both directions: too wide for independent
    parts, potentially far too narrow for correlated ones."""
    with pytest.raises(ValueError, match="needs the per-item values"):
        combine("total", {"part_a": []})
    with pytest.raises(ValueError, match="no parts"):
        combine("total", {})


def test_combine_records_the_effective_n_against_the_real_one():
    m, d = combine("total", {"a": [1, 0] * 20, "b": [1] * 30}, weights={"a": 2.0, "b": 1.0}, seed=0)
    assert d["combined_from"] == {"a": 40, "b": 30}
    assert m.n == 110  # 40*2 + 30
    assert any("effective n" in c for c in d["caveats"])
    assert d["reliable"] is False


def test_combine_rejects_unknown_or_negative_weights():
    with pytest.raises(ValueError, match="unknown parts"):
        combine("t", {"a": [1, 0]}, weights={"z": 1.0})
    with pytest.raises(ValueError, match="negative weight"):
        combine("t", {"a": [1, 0]}, weights={"a": -1.0})


def test_compare_many_applies_holm_across_the_family():
    """Six metrics is fifteen tests; at alpha=0.05 that manufactures a winner."""
    import random

    rng = random.Random(0)
    samples = {f"m{i}": [1 if rng.random() < 0.4 else 0 for _ in range(200)] for i in range(6)}
    metrics = [calibrate(n, s, method="heuristic", seed=0)[0] for n, s in samples.items()]
    out = compare_many(metrics, samples=samples)
    assert out["n_comparisons"] == 15
    assert out["n_paired"] == 15
    assert out["separated_after_holm"] == []


def test_compare_many_without_samples_says_nothing_could_be_tested():
    metrics = [calibrate(n, [1, 0] * 50, method="heuristic", seed=0)[0] for n in ("a", "b")]
    out = compare_many(metrics)
    assert out["n_paired"] == 0
    assert "only the conservative interval test" in out["summary"]


def test_compare_many_needs_unique_names_and_two_metrics():
    m, _ = calibrate("same", [1, 0] * 10, method="heuristic", seed=0)
    with pytest.raises(ValueError, match="at least two"):
        compare_many([m])
    with pytest.raises(ValueError, match="unique"):
        compare_many([m, m])


def test_minimum_n_is_labelled_an_estimate_and_validates_inputs():
    assert minimum_n_for_width(0.5, 0.1) > minimum_n_for_width(0.5, 0.2)
    with pytest.raises(ValueError, match=r"p must be in"):
        minimum_n_for_width(1.5, 0.1)
    with pytest.raises(ValueError, match="width must be positive"):
        minimum_n_for_width(0.5, 0)
    with pytest.raises(ValueError, match="confidence must be"):
        minimum_n_for_width(0.5, 0.1, confidence=0.80)


# ---------------------------------------------------------------------------
# service
# ---------------------------------------------------------------------------
def test_auth_is_required_unless_opened_explicitly(monkeypatch):
    monkeypatch.delenv("VIDIMUS_SERVICE_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="never inferred from a missing"):
        ServiceConfig().validate()
    ServiceConfig(allow_unauthenticated=True).validate()  # explicit: allowed


def test_a_short_token_is_refused():
    with pytest.raises(RuntimeError, match="guessable"):
        ServiceConfig(token="short").validate()
    with pytest.raises(RuntimeError, match="shorter than 32"):
        ServiceConfig(token="t" * 31).validate()


def test_a_token_that_is_not_ascii_is_refused_not_a_crash():
    from vidimus.service import TokenPolicy, require_token

    fastapi = pytest.importorskip("fastapi")
    with pytest.raises(fastapi.HTTPException) as e:
        TokenPolicy("t" * 32).check("Bearer é")
    assert e.value.status_code == 403
    with pytest.raises(fastapi.HTTPException) as e:
        require_token(ServiceConfig(token="t" * 32))("Bearer é")
    assert e.value.status_code == 401


def test_health_shows_that_a_service_is_open():
    info = service_info(ServiceConfig(allow_unauthenticated=True))
    assert info["open_by_configuration"] is True
    assert "allow_unauthenticated=True" in info["note"]


def test_token_comparison_is_constant_time():
    """A byte-by-byte comparison leaks the token prefix through timing."""
    import inspect

    from vidimus import service

    assert "hmac.compare_digest" in inspect.getsource(service.require_token)


def test_an_open_service_lets_calls_through_without_a_token():
    check = require_token(ServiceConfig(allow_unauthenticated=True))
    assert check(None) is None


def test_a_signed_response_must_state_its_scope():
    """A signature with no stated scope invites integrity to be read as a
    verdict on correctness."""
    with pytest.raises(ValueError, match="what it attests and what it does not"):
        build_envelope(
            assessment={"verdict": "conforms"},
            attests=[],
            does_not_attest=[],
            signature={"sig": "..."},
        )


def test_the_envelope_keeps_integrity_and_assessment_apart():
    env = build_envelope(
        assessment={"verdict": "conforms", "confidence": 0.8},
        attests=["this conclusion was reached by this pipeline"],
        does_not_attest=["that the implementation is standards-compliant"],
        signature={"sig": "abc"},
        key_id="k1",
        verified=True,
    )
    assert set(env) >= {"assessment", "integrity", "signature", "issued_at"}
    assert env["assessment"]["verdict"] == "conforms"
    assert "verdict" not in env["integrity"]
    dna = env["integrity"]["does_not_attest"]
    assert any("factually correct" in d for d in dna)
    assert any("whose key this is" in d for d in dna)


def test_an_unsigned_envelope_needs_no_scope():
    env = build_envelope(assessment={"x": 1}, attests=[], does_not_attest=[])
    assert env["integrity"]["signed"] is False
    assert "signature" not in env


# ---------------------------------------------------------------------------
# Promoted from the sidecar: the richer auth implementation
# ---------------------------------------------------------------------------
def test_load_token_refuses_an_unconfigured_service(monkeypatch):
    """An open service hands a signature from the production key to anyone who
    can reach it, so defaulting to open on an unset variable is not an option."""
    from vidimus.service import AuthConfigError, load_token

    for v in ("VIDIMUS_AUTH_TOKEN", "VIDIMUS_AUTH_TOKEN_FILE", "VIDIMUS_ALLOW_INSECURE"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(AuthConfigError, match="Refusing to start"):
        load_token()


def test_load_token_reads_a_file_as_well_as_a_variable(tmp_path, monkeypatch):
    """A token in an environment variable is visible in ps, in a container
    inspect, and in any crash dump that captures the environment."""
    from vidimus.service import load_token

    monkeypatch.delenv("VIDIMUS_AUTH_TOKEN", raising=False)
    f = tmp_path / "token"
    f.write_text("t" * 40 + "\n")
    monkeypatch.setenv("VIDIMUS_AUTH_TOKEN_FILE", str(f))
    tok, src = load_token()
    assert tok == "t" * 40
    assert src.startswith("file ")


def test_load_token_enforces_a_minimum_length(monkeypatch):
    from vidimus.service import MIN_TOKEN_LENGTH, AuthConfigError, load_token

    assert MIN_TOKEN_LENGTH == 32
    monkeypatch.setenv("VIDIMUS_AUTH_TOKEN", "short")
    with pytest.raises(AuthConfigError, match="shorter than 32"):
        load_token()


def test_an_unreadable_token_file_is_a_startup_error(tmp_path, monkeypatch):
    from vidimus.service import AuthConfigError, load_token

    monkeypatch.delenv("VIDIMUS_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("VIDIMUS_AUTH_TOKEN_FILE", str(tmp_path / "absent"))
    with pytest.raises(AuthConfigError, match="cannot be read"):
        load_token()


def test_the_insecure_escape_hatch_must_be_explicit(monkeypatch):
    from vidimus.service import load_token

    for v in ("VIDIMUS_AUTH_TOKEN", "VIDIMUS_AUTH_TOKEN_FILE"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("VIDIMUS_ALLOW_INSECURE", "1")
    tok, src = load_token()
    assert tok is None
    assert "disabled" in src


def test_missing_and_wrong_credentials_get_different_status_codes():
    """401 says 'you have not authenticated' and carries the challenge; 403
    says 'you have, and you may not'. Answering 401 for a wrong token invites
    a client to retry the same bad token forever."""
    from fastapi import HTTPException

    from vidimus.service import TokenPolicy

    policy = TokenPolicy("k" * 40, "test")

    with pytest.raises(HTTPException) as missing:
        policy.check(None)
    assert missing.value.status_code == 401
    assert missing.value.headers["WWW-Authenticate"] == "Bearer"

    with pytest.raises(HTTPException) as malformed:
        policy.check("Basic abc")
    assert malformed.value.status_code == 401

    with pytest.raises(HTTPException) as wrong:
        policy.check("Bearer " + "w" * 40)
    assert wrong.value.status_code == 403
    assert "WWW-Authenticate" not in (wrong.value.headers or {})


def test_a_correct_token_passes_and_a_disabled_policy_lets_everything_through():
    from vidimus.service import TokenPolicy

    assert TokenPolicy("k" * 40, "t").check("Bearer " + "k" * 40) is None
    assert TokenPolicy(None, "disabled").check(None) is None


def test_the_token_is_never_logged_only_its_fingerprint(caplog):
    import logging

    from vidimus.service import TokenPolicy, token_fingerprint

    secret = "s" * 40
    with caplog.at_level(logging.WARNING):
        TokenPolicy(secret, "test")
    joined = " ".join(r.getMessage() for r in caplog.records)
    assert secret not in joined
    assert token_fingerprint(secret)[:12] in joined


# ---------------------------------------------------------------------------
# wilson_interval, promoted because three copies existed
# ---------------------------------------------------------------------------
def test_wilson_at_zero_observations_is_the_whole_interval():
    """Three copies existed and two disagreed here: research returned
    (0.0, 1.0) and the sidecar returned None. With no observations the
    proportion can be anything in [0, 1]."""
    from vidimus.metrics import wilson_interval

    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_matches_the_known_value():
    from vidimus.metrics import wilson_interval

    lo, hi = wilson_interval(92, 200)
    assert lo == pytest.approx(0.3923, abs=5e-4)
    assert hi == pytest.approx(0.5292, abs=5e-4)


def test_wilson_stays_inside_the_unit_interval_at_the_extremes():
    """The normal approximation returns bounds outside [0, 1] here, which is
    where conformance rates usually sit."""
    from vidimus.metrics import wilson_interval

    for k, n in ((0, 10), (10, 10), (1, 1000), (999, 1000)):
        lo, hi = wilson_interval(k, n)
        assert 0.0 <= lo <= hi <= 1.0


def test_wilson_refuses_impossible_counts():
    from vidimus.metrics import wilson_interval

    with pytest.raises(ValueError, match=r"must be in \[0, 2\]"):
        wilson_interval(5, 2)
