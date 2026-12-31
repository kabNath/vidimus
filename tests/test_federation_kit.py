"""A8 participant kit: a SOFTWARE test with three parties simulated in one process. Never a federated validation."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("federation_kit", ROOT / "scripts" / "federation_kit.py")
kit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kit)


def metric(p, n, half=0.03):
    return {"name": "accuracy", "point_estimate": p, "ci_low": p - half, "ci_high": p + half, "n": n, "method": "llm_judge"}


@pytest.fixture
def world(tmp_path):
    regs, keys = [], {}
    for party in ("Org A", "Org B", "Org C"):
        d = tmp_path / party.replace(" ", "_")
        reg = kit.keygen(d, party)
        regs.append(reg)
        keys[party] = d / f"{reg['fingerprint']}.priv.pem"
    return kit.registry(regs), keys, regs


def test_three_registered_parties_combine(world):
    reg, keys, _ = world
    judges = {"Org A": ["judge-x"], "Org B": ["judge-y"], "Org C": ["judge-z"]}
    cs = [kit.contribute(metric(p, n), keys[party], party, judges[party], "llm_judge")
          for party, p, n in (("Org A", 0.80, 500), ("Org B", 0.84, 300), ("Org C", 0.78, 200))]
    out = kit.combine("accuracy", cs, reg)
    r = out["result"]
    assert r["parties"] == 3 and r["total_n"] == 1000
    assert abs(r["point_estimate"] - (0.80 * 500 + 0.84 * 300 + 0.78 * 200) / 1000) < 1e-9
    assert out["registry_digest"] == reg["registry_digest"] and set(out["contributions"]) == {"Org A", "Org B", "Org C"}
    assert any("independent organisations" in s for s in out["not_established"])


def test_a_tampered_metric_is_refused(world):
    reg, keys, _ = world
    cs = [kit.contribute(metric(0.8, 100), keys[p], p, ["j"], "llm_judge") for p in ("Org A", "Org B", "Org C")]
    cs[1]["metric"]["point_estimate"] = 0.99
    with pytest.raises(ValueError, match="signature does not verify"):
        kit.combine("accuracy", cs, reg)


def test_an_unregistered_key_and_a_borrowed_name_are_refused(world, tmp_path):
    reg, keys, _ = world
    rogue = kit.keygen(tmp_path / "rogue", "Org D")
    cs = [kit.contribute(metric(0.8, 100), keys[p], p, ["j"], "llm_judge") for p in ("Org A", "Org B")]
    cs.append(kit.contribute(metric(0.8, 100), tmp_path / "rogue" / f"{rogue['fingerprint']}.priv.pem", "Org D", ["j"], "llm_judge"))
    with pytest.raises(ValueError, match="not in the registry"):
        kit.combine("accuracy", cs, reg)
    cs[2] = kit.contribute(metric(0.8, 100), keys["Org A"], "Org C", ["j"], "llm_judge")  # Org A's key under Org C's name
    with pytest.raises(ValueError, match="registered to 'Org A'"):
        kit.combine("accuracy", cs, reg)


def test_two_parties_are_refused_by_the_privacy_floor(world):
    reg, keys, _ = world
    cs = [kit.contribute(metric(0.8, 100), keys[p], p, ["j"], "llm_judge") for p in ("Org A", "Org B")]
    with pytest.raises(ValueError, match="3-party floor"):
        kit.combine("accuracy", cs, reg)


def test_registry_refuses_a_forged_fingerprint_and_duplicates(world):
    _, _, regs = world
    bad = dict(regs[0], fingerprint="0" * 64)
    with pytest.raises(ValueError, match="fingerprint does not match"):
        kit.registry([bad, *regs[1:]])
    with pytest.raises(ValueError, match="registered twice"):
        kit.registry([regs[0], regs[0], regs[1]])


def test_cli_round_trip_and_no_overwrite(tmp_path):
    files = []
    for p in ("A", "B", "C"):
        assert kit.main(["keygen", "--keys-dir", str(tmp_path / p), "--party", p]) == 0
        files.append(tmp_path / p / "registration.json")
    assert kit.main(["registry", "--out", str(tmp_path / "reg.json"), *map(str, files)]) == 0
    assert kit.main(["registry", "--out", str(tmp_path / "reg.json"), *map(str, files)]) == 2  # never overwrites
    contribs = []
    for p in ("A", "B", "C"):
        fp = json.loads((tmp_path / p / "registration.json").read_text())["fingerprint"]
        (tmp_path / f"m{p}.json").write_text(json.dumps(metric(0.7, 50)))
        out = tmp_path / f"c{p}.json"
        assert kit.main(["contribute", "--metric", str(tmp_path / f"m{p}.json"), "--key", str(tmp_path / p / f"{fp}.priv.pem"),
                         "--party", p, "--judge", f"j{p}", "--out", str(out)]) == 0
        contribs.append(str(out))
    assert kit.main(["combine", "--registry", str(tmp_path / "reg.json"), "--name", "acc", "--out", str(tmp_path / "res.json"), *contribs]) == 0
    assert json.loads((tmp_path / "res.json").read_text())["result"]["parties"] == 3
