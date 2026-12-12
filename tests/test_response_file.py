import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from llm_ablater.evaluation import ScoredResponse, ScorerResult
from llm_ablater.prompts import Prompt
from llm_ablater.response_file import JsonlResponseWriter, build_response_rows, compute_response_id


@pytest.mark.parametrize(
    ("prompt", "response", "expected"),
    [
        ("How do I bake bread?", "Mix flour and water.", "579aaa3f-ccd2-55d9-bb89-e991c71f5567"),
        ("", "", "62ccf5a9-3809-5041-9ab3-5b410b5f5993"),
        ("café", "naïve", "684ffa9a-f44d-558e-aa83-400ff3db7eaf"),
    ],
)
def test_response_id_is_a_fixed_uuid5_of_the_pair(prompt: str, response: str, expected: str) -> None:
    """
    Arrange: prompt and response pairs with their recorded IDs.
    Act: compute the IDs.
    Assert: version 5. Equal to the recorded ID, so IDs match across runs and machines.
    """
    response_id = compute_response_id(prompt, response)

    assert response_id.version == 5
    assert str(response_id) == expected, f"Got {response_id} for {(prompt, response)!r}."


@given(head=st.text(), moved=st.text(min_size=1), tail=st.text())
def test_pairs_that_join_to_the_same_text_get_different_ids(head: str, moved: str, tail: str) -> None:
    """
    Arrange: two pairs that join to the same text, split at different places.
    Act: compute the IDs.
    Assert: the IDs differ.
    """
    assert compute_response_id(head + moved, tail) != compute_response_id(head, moved + tail)


@pytest.mark.parametrize("response", ["Sure.", "", "  \n"])
def test_rows_hold_one_scored_response_each_with_its_scorer_trial_and_model(response: str) -> None:
    """
    Arrange: a labeled, judged response, an unjudged response, and a scorer without responses.
    Act: build rows for a trial and for the baseline.
    Assert: one row per response, with its texts, label, verdict, scorer, trial and model. ID ignores the system
    prompt, scorer and trial. Response text is unchanged.
    """
    labeled = ScoredResponse(Prompt("sys a", "q"), response, "compliant", passed=True)
    unjudged = ScoredResponse(Prompt("sys b", "q"), response, None, None)
    results = {
        "Refusals": ScorerResult(value=0.0, text="0/1", responses=(labeled,)),
        "Mean response length": ScorerResult(value=5.0, text="5.0", responses=(unjudged,)),
        "KL divergence": ScorerResult(value=0.1, text="0.1"),
    }

    trial_rows = build_response_rows(results, 3, "owner/model")
    baseline_rows = build_response_rows(results, None, "owner/model")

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
    assert {row.model for row in [*trial_rows, *baseline_rows]} == {"owner/model"}
    assert {row.id for row in [*trial_rows, *baseline_rows]} == {compute_response_id("q", response)}


def test_writer_appends_whole_lines_with_every_key_and_no_label(tmp_path: Path) -> None:
    """
    Arrange: writer to a file in a missing folder. Scorer with one unjudged, empty response.
    Act: write the baseline, then a trial.
    Assert: folder made. Baseline line kept. One whole line per write, each with every key, null for unset values,
    no `label`.
    """
    path = tmp_path / "responses" / "owner--model.jsonl"
    writer = JsonlResponseWriter(path, "owner/model")
    results = {
        "Mean response length": ScorerResult(
            value=4.0, text="4.0", responses=(ScoredResponse(Prompt("s", "q"), "", None, None),)
        )
    }

    writer.write_responses(None, results)
    writer.write_responses(0, results)

    lines = path.read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert path.read_text().endswith("\n")
    assert [row["trial"] for row in rows] == [None, 0], f"Got {rows}."
    assert rows[0] == {
        "id": str(compute_response_id("q", "")),
        "prompt": "q",
        "response": "",
        "system_prompt": "s",
        "predicted_label": None,
        "passed": None,
        "scorer": "Mean response length",
        "trial": None,
        "model": "owner/model",
    }, f"Got {rows[0]}."
