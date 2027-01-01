"""B10 card and package rules. Small fixtures only: no model is loaded."""
import json

import pytest
import yaml

from research.posttrain import cards, release

PPL = {"perplexity": 31.849, "cross_entropy_nats": 3.461, "cross_entropy_bits": 4.99, "tokens_evaluated": 291643,
       "windows": 285, "stride": 1024, "context": 1024, "method": "token-weighted"}
VERIFY = {"checkpoint": {"config": {"budget_tokens": 487965484.0, "tokens_per_parameter": 4.96,
                                    "geometry": {"layers": 12, "heads": 12, "d_model": 768, "context": 1024}, "vocab": 16384},
                         "model": {"parameters": 98342400}}, "provenance": {}}
PLOTS = {"summary": {"final_tokens_seen": 487882752, "best_val_loss": 3.49, "best_val_step": 4400, "final_val_loss": 3.499,
                     "final_val_perplexity": 33.08, "logged_steps": 4963}}
RECORD = {"git": {"commit": "a5a9ec4b3b60c49c2fd3ca0762374d2ba57fa562"}, "metrics": {"tokens_seen": 487882752}}


def card(**kw):
    return cards.model_card(verify=VERIFY, plots=PLOTS, evaluate={"perplexity": PPL}, export={}, generate={},
                            record=RECORD, **kw)


def test_card_states_tokens_seen_not_the_budget_and_the_real_commit():
    c = card()
    assert "| Training tokens seen | 487,882,752 (planned budget 487,965,484) |" in c
    assert "487965484.0000" not in c
    assert "git checkout a5a9ec4b3b60c49c2fd3ca0762374d2ba57fa562" in c and "<commit" not in c


def test_card_front_matter_is_valid_yaml_with_model_index_and_a_licence_marked_as_proposed():
    c = card()
    fm = yaml.safe_load(c.split("---")[1])
    assert fm["license"] == "cc-by-sa-4.0"
    assert "proposed, pending the owner's decision" in c.split("---")[1]
    m = fm["model-index"][0]["results"][0]
    assert m["dataset"]["split"] == "test" and m["dataset"]["revision"] == cards.WIKITEXT_REVISION
    assert m["metrics"][0]["value"] == 31.849


def test_card_keeps_negative_downstream_results():
    c = card(downstream=["B4: FAILED its gate"])
    assert "including the negative ones" in c and "- B4: FAILED its gate" in c


def test_no_model_index_without_a_measured_perplexity():
    assert cards.model_index(name="x", evaluate={}) == []


def test_report_names_the_run_not_its_absolute_path(tmp_path):
    r = cards.experiment_report(run_dir=tmp_path / "20261221T171020Z", verify=VERIFY, plots=PLOTS,
                                evaluate={"perplexity": PPL}, export={}, generate={})
    assert str(tmp_path) not in r and "`20261221T171020Z`" in r


def test_titles_need_an_empty_row_on_each_side():
    rows = ["", " = Valkyria Chronicles III = \n", "", " text \n", " Note : Pos \n", " = Position ; GP = \n",
            " more \n", "", " = Gambia women 's national football team = \n", "", " = = Section = = \n", ""]
    titles, count = release.article_titles(rows)
    assert titles == ["Valkyria Chronicles III", "Gambia women's national football team"] and count == 2


def test_tokenizer_files_declare_no_end_token_and_only_two_model_inputs(tmp_path):
    t = tmp_path / "tokenizer.json"
    t.write_text(json.dumps({"added_tokens": [{"content": "<|endoftext|>", "special": True}]}))
    files = release.tokenizer_files(t, 1024)
    cfg = files["tokenizer_config.json"]
    assert cfg["model_input_names"] == ["input_ids", "attention_mask"]
    assert cfg["eos_token"] is None and cfg["bos_token"] is None and cfg["pad_token"] == "<|endoftext|>"
    assert files["generation_config.json"]["eos_token_id"] is None
    t.write_text(json.dumps({"added_tokens": [{"content": "<s>", "special": True}]}))
    with pytest.raises(SystemExit):
        release.tokenizer_files(t, 1024)


def test_private_path_pattern():
    assert release.PRIVATE.search("see /mnt/d/ai-assurance-bench/x") and release.PRIVATE.search("/home/someone/x")
    assert not release.PRIVATE.search("research/launch/run_overnight.sh")


def test_private_path_pattern_covers_more_machines_and_spares_relative_paths():
    for text in ('"/home/alice"', "/root/.cache", "/tmp/run", "C:\\Users\\x", "C:\\\\Users\\\\x", "/Users/bob/x"):
        assert release.PRIVATE.search(text), text
    for text in ("/homeland", "tmp/run", "Users guide", "runs/20261221T171020Z/record.signed.json"):
        assert not release.PRIVATE.search(text), text


def test_tokens_seen_come_from_the_signed_record_when_the_log_stops_early():
    plots = {"summary": {**PLOTS["summary"], "final_tokens_seen": 480000000}}
    c = cards.model_card(verify=VERIFY, plots=plots, evaluate={"perplexity": PPL}, export={}, generate={}, record=RECORD)
    assert "| Training tokens seen | 487,882,752" in c


def test_windows_are_named_by_their_stride():
    assert "non-overlapping windows" in json.dumps(cards.model_index(name="x", evaluate={"perplexity": PPL}))
    overlapping = cards.model_index(name="x", evaluate={"perplexity": {**PPL, "stride": 512}})
    assert "windows with stride 512" in json.dumps(overlapping) and "non-overlapping" not in json.dumps(overlapping)


def test_export_check_and_statement_are_read_not_assumed():
    assert release._export_check_text(None).startswith("not checked")
    receipt = {"tensors": {"tensors": 148, "missing": [], "different": ["h.0.attn"]},
               "test_perplexity_from_export": {"perplexity": 31.8434}}
    assert "147 of 148 tensors bit-identical, test perplexity 31.843" in release._export_check_text(receipt)
    assert "not signed" in release._statement_text({"schema": "x"})
    assert "**signed**" in release._statement_text({"schema": "x", "signature": "ab"})
    assert "No retrospective statement" in release._statement_text(None)


def test_the_freeze_shown_is_the_last_one_taken_before_the_run(tmp_path):
    for stamp in ("20261220T100000Z", "20261221T165837Z", "20261222T090000Z"):
        (tmp_path / f"pip-freeze-{stamp}.txt").write_text(stamp)
    assert release._freeze_before(tmp_path, "2026-12-21T17:10:28+00:00").read_text() == "20261221T165837Z"
    assert release._freeze_before(tmp_path, "2026-12-19T00:00:00+00:00") is None
