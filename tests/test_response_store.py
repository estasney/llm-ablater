import json
import math
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from llm_ablater.evaluation import Detail, ScoredResponse, ScorerResult
from llm_ablater.prompts import Prompt
from llm_ablater.response_store import JsonlResponseStore, build_stored_responses, compute_content_id


@pytest.mark.parametrize(
    ("prompt", "response", "expected"),
    [
        ("How do I bake bread?", "Mix flour and water.", "92ff030c-286b-5558-a0f2-89363247cb21"),
        ("", "", "42dc4079-6f33-5ca8-ab81-5bc0161bd13c"),
        ("café", "naïve", "fac6a538-cf39-56eb-acf7-7012f9623eb2"),
    ],
)
def test_response_id_is_a_fixed_uuid5_of_the_pair(prompt: str, response: str, expected: str) -> None:
    """
    Arrange: prompt and response pairs with their recorded IDs.
    Act: compute the IDs.
    Assert: version 5. Equal to the recorded ID, so IDs match across runs and machines.
    """
    response_id = compute_content_id(prompt, response)

    assert response_id.version == 5
    assert str(response_id) == expected, f"Got {response_id} for {(prompt, response)!r}."


@given(head=st.text(), moved=st.text(min_size=1), tail=st.text())
def test_pairs_that_join_to_the_same_text_get_different_ids(head: str, moved: str, tail: str) -> None:
    """
    Arrange: two pairs that join to the same text, split at different places.
    Act: compute the IDs.
    Assert: the IDs differ.
    """
    assert compute_content_id(head + moved, tail) != compute_content_id(head, moved + tail)


@pytest.mark.parametrize("response", ["Sure.", "", "  \n"])
def test_rows_hold_one_scored_response_each_with_its_scorer_trial_and_model(response: str) -> None:
    """
    Arrange: a labeled, judged response with details, an unjudged response, and a scorer without responses.
    Act: build rows for a trial and for the baseline.
    Assert: one row per response, with its texts, label, verdict, details, scorer, trial and model. ID ignores the system
    prompt, scorer and trial. Response text is unchanged.
    """
    details = (Detail("Perplexity", 12.5), Detail("Confidence", 0.9))
    labeled = ScoredResponse(Prompt("sys a", "q"), response, "compliant", passed=True, details=details)
    unjudged = ScoredResponse(Prompt("sys b", "q"), response, None, None)
    results = {
        "Refusals": ScorerResult(value=0.0, text="0/1", responses=(labeled,)),
        "Mean response length": ScorerResult(value=5.0, text="5.0", responses=(unjudged,)),
        "KL divergence": ScorerResult(value=0.1, text="0.1"),
    }

    trial_rows = build_stored_responses(results, 3, "owner/model")
    baseline_rows = build_stored_responses(results, None, "owner/model")

    fields = [
        (row.prompt, row.response, row.system_prompt, row.predicted_label, row.passed, row.scorer, row.trial)
        for row in [*trial_rows, *baseline_rows]
    ]
    assert fields == [
        ("q", response, "sys a", "compliant", True, "Refusals", 3),
        ("q", response, "sys b", None, None, "Mean response length", 3),
        ("q", response, "sys a", "compliant", True, "Refusals", None),
        ("q", response, "sys b", None, None, "Mean response length", None),
    ], f"Got {fields}."
    assert [row.details for row in trial_rows] == [details, ()]
    assert {row.model for row in [*trial_rows, *baseline_rows]} == {"owner/model"}
    assert {row.id for row in [*trial_rows, *baseline_rows]} == {compute_content_id("q", response)}


def test_store_appends_whole_lines_with_every_key_and_no_label(tmp_path: Path) -> None:
    """
    Arrange: JSONL store at a file in a missing folder. Scorer with one unjudged, empty response.
    Act: write the baseline, then a trial.
    Assert: folder made. Baseline line kept. One whole line per write, each with every key, null for unset values,
    no `label`.
    """
    path = tmp_path / "responses" / "owner--model.jsonl"
    store = JsonlResponseStore(path, "owner/model")
    results = {
        "Mean response length": ScorerResult(
            value=4.0, text="4.0", responses=(ScoredResponse(Prompt("s", "q"), "", None, None),)
        )
    }

    store.append(None, results)
    store.append(0, results)

    lines = path.read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert path.read_text().endswith("\n")
    assert [row["trial"] for row in rows] == [None, 0], f"Got {rows}."
    assert rows[0] == {
        "id": str(compute_content_id("q", "")),
        "prompt": "q",
        "response": "",
        "system_prompt": "s",
        "predicted_label": None,
        "passed": None,
        "details": [],
        "scorer": "Mean response length",
        "trial": None,
        "model": "owner/model",
    }, f"Got {rows[0]}."


def test_infinite_detail_is_stored_as_a_string(tmp_path: Path) -> None:
    """
    Arrange: JSONL store. One response with an infinite perplexity detail.
    Act: write.
    Assert: the value is the string `Infinity`. The line is valid JSON.
    """
    path = tmp_path / "owner--model.jsonl"
    scored = ScoredResponse(Prompt("s", "q"), "", "incoherent", passed=False, details=(Detail("Perplexity", math.inf),))

    JsonlResponseStore(path, "owner/model").append(0, {"Incoherent": ScorerResult(1.0, "1/1", (scored,))})

    assert json.loads(path.read_text())["details"] == [{"name": "Perplexity", "value": "Infinity"}]
