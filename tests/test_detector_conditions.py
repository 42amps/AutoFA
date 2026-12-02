# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conditioned rubric detectors keep candidate identity across trace windows."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from autofa.detectors.detector import Detector
from autofa.detectors.rubric import DetectorRubric, RubricCondition
from autofa.taxonomy.models import ProviderResponse


def _citation(index: int, claim: str) -> dict[str, Any]:
    return {
        "source_type": "trace_event",
        "event_ref": index,
        "artifact_ref": {"artifact_idx": None, "name": None},
        "claim": claim,
        "evidence": claim,
    }


def _candidate(
    candidate_id: str,
    gap: str,
    statuses: dict[str, str],
    *,
    event_index: int,
    source_candidate_ids: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "gap": gap,
        **(
            {"source_candidate_ids": source_candidate_ids}
            if source_candidate_ids is not None
            else {}
        ),
        "conditions": [
            {
                "condition_id": condition_id,
                "status": status,
                "rationale": f"{condition_id} is {status}",
                "citations": (
                    [_citation(event_index, f"{condition_id} evidence")]
                    if status != "unknown"
                    else []
                ),
            }
            for condition_id, status in statuses.items()
        ],
    }


class _ConditionProvider:
    model = "condition-judge"
    api = "chat_completions"
    endpoint = "https://judge.example/v1"
    api_key_env = "none"  # pragma: allowlist secret
    request_options: dict[str, Any] = {}
    timeout_seconds = 30.0
    max_retries = 0
    backoff_seconds = 0.0
    supports_images = False

    def __init__(self, answers: list[dict[str, Any]]) -> None:
        self.answers = answers
        self.states: list[dict[str, Any]] = []

    def evaluate(
        self,
        state: dict[str, Any],
        questions: dict[str, dict[str, Any]],
        **_kwargs: Any,
    ) -> ProviderResponse:
        assert set(questions) == {"candidate_evidence"}
        self.states.append(state)
        answer = self.answers[len(self.states) - 1]
        return ProviderResponse(
            self.model,
            {
                "candidate_evidence": {
                    "type": "structured",
                    "value": answer,
                }
            },
            {"input_tokens": 1},
        )


def _rubric() -> DetectorRubric:
    return DetectorRubric(
        rubric_id="premature-termination",
        version="test-v1",
        body="Assess one consciously accepted retained task gap.",
        conditions=(
            RubricCondition("obligation", "The gap violates a task obligation."),
            RubricCondition("known", "The agent recognizes the gap."),
            RubricCondition("accepted", "The agent chooses not to resolve it."),
            RubricCondition("retained", "The same gap remains at termination."),
        ),
    )


def _event(index: int, text: str) -> dict[str, Any]:
    return {
        "event_ref": {"event_idx": index, "role": "assistant"},
        "parts": [{"text": text}],
    }


def _incident() -> dict[str, Any]:
    return {
        "id": "run:task:0",
        "task": "Implement all required behavior.",
        "reward": 0,
        "evidence": [
            {
                "kind": "bounded_ordered_trace_digest",
                "observation": {"ordered_trace": [_event(0, "I may leave a required stub.")]},
            }
        ],
    }


def _windows() -> list[dict[str, Any]]:
    return [
        {
            "window": {"index": 0, "count": 2, "start_event_idx": 0, "end_event_idx": 0},
            "ordered_trace": [_event(0, "A required behavior is missing.")],
            "terminal_anchor": [_event(2, "Final state")],
        },
        {
            "window": {"index": 1, "count": 2, "start_event_idx": 1, "end_event_idx": 2},
            "ordered_trace": [_event(1, "I will stop and leave it.")],
            "terminal_anchor": [_event(2, "Final state")],
        },
    ]


def test_rollout_reconciliation_can_link_one_gap_across_windows() -> None:
    first = _candidate(
        "candidate-1",
        "required parser branch",
        {
            "obligation": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    second = _candidate(
        "candidate-1",
        "required parser branch",
        {
            "obligation": "unknown",
            "known": "unknown",
            "accepted": "supported",
            "retained": "supported",
        },
        event_index=1,
    )
    reconciled = _candidate(
        "parser-gap",
        "required parser branch",
        {
            "obligation": "supported",
            "known": "supported",
            "accepted": "supported",
            "retained": "supported",
        },
        event_index=1,
        source_candidate_ids=["window-1:candidate-1", "window-2:candidate-1"],
    )
    reconciled["conditions"][0] = copy.deepcopy(first["conditions"][0])
    reconciled["conditions"][1] = copy.deepcopy(first["conditions"][1])
    for condition in reconciled["conditions"]:
        for citation in condition["citations"]:
            citation["claim"] = f"Reconciled: {citation['claim']}"
            citation["evidence"] = f"Paraphrased: {citation['evidence']}"
    provider = _ConditionProvider(
        [
            {"evidence_support": "partial", "candidates": [first]},
            {"evidence_support": "partial", "candidates": [second]},
            {"evidence_support": "complete", "candidates": [reconciled]},
        ]
    )

    result = Detector(None, provider, _rubric()).detect(_incident(), windows=_windows())

    assert result.verdict == "observed"
    assert result.provider_calls == 3
    assert result.reconciliation is not None
    assert result.reconciliation["method"] == "llm_rollout_reconciliation"
    assert result.review_status == "screened_only"
    assert [condition["status"] for condition in result.conditions] == ["supported"] * 4
    assert len(result.citations) == 4
    assert "reward" not in json.dumps(provider.states)
    assert "windows" not in provider.states[2]
    assert "evidence" not in provider.states[2]["incident"]


def test_reconciliation_does_not_join_unrelated_gaps() -> None:
    partial = {
        "obligation": "supported",
        "known": "supported",
        "accepted": "unknown",
        "retained": "unknown",
    }
    provider = _ConditionProvider(
        [
            {
                "evidence_support": "partial",
                "candidates": [_candidate("a", "parser gap", partial, event_index=0)],
            },
            {
                "evidence_support": "partial",
                "candidates": [_candidate("b", "logging gap", partial, event_index=1)],
            },
            {"evidence_support": "complete", "candidates": []},
        ]
    )

    result = Detector(None, provider, _rubric()).detect(_incident(), windows=_windows())

    assert result.verdict == "not_observed"
    assert result.candidates == ()


def test_reconciliation_rejects_positive_without_source_witnesses() -> None:
    partial = {
        "obligation": "supported",
        "known": "supported",
        "accepted": "unknown",
        "retained": "unknown",
    }
    synthesized = _candidate(
        "combined",
        "invented combined gap",
        {condition.id: "supported" for condition in _rubric().conditions},
        event_index=1,
        source_candidate_ids=[],
    )
    provider = _ConditionProvider(
        [
            {
                "evidence_support": "partial",
                "candidates": [_candidate("a", "parser gap", partial, event_index=0)],
            },
            {
                "evidence_support": "partial",
                "candidates": [_candidate("b", "logging gap", partial, event_index=1)],
            },
            {"evidence_support": "complete", "candidates": [synthesized]},
            {"evidence_support": "complete", "candidates": [synthesized]},
        ]
    )

    with pytest.raises(RuntimeError, match="requires source_candidate_ids"):
        Detector(None, provider, _rubric()).detect(_incident(), windows=_windows())


def test_conditioned_windows_without_candidates_skip_reconciliation() -> None:
    provider = _ConditionProvider(
        [
            {"evidence_support": "complete", "candidates": []},
            {"evidence_support": "complete", "candidates": []},
        ]
    )

    result = Detector(None, provider, _rubric()).detect(
        _incident(),
        windows=_windows(),
    )

    assert result.verdict == "not_observed"
    assert result.reconciliation is None
    assert len(provider.states) == 2


def test_reconciliation_is_not_mislabeled_as_review_disagreement() -> None:
    first = _candidate(
        "gap",
        "required parser branch",
        {
            "obligation": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    second = _candidate(
        "gap",
        "required parser branch",
        {
            "obligation": "unknown",
            "known": "unknown",
            "accepted": "supported",
            "retained": "supported",
        },
        event_index=1,
    )
    reconciled = _candidate(
        "gap",
        "required parser branch",
        {condition.id: "supported" for condition in _rubric().conditions},
        event_index=1,
        source_candidate_ids=["window-1:gap", "window-2:gap"],
    )
    reconciled["conditions"][0] = copy.deepcopy(first["conditions"][0])
    reconciled["conditions"][1] = copy.deepcopy(first["conditions"][1])
    provider = _ConditionProvider(
        [
            {"evidence_support": "partial", "candidates": [first]},
            {"evidence_support": "partial", "candidates": [first]},
            {"evidence_support": "partial", "candidates": [second]},
            {"evidence_support": "partial", "candidates": [second]},
            {"evidence_support": "complete", "candidates": [reconciled]},
        ]
    )

    result = Detector(None, provider, _rubric(), second_pass="llm").detect(
        _incident(),
        windows=_windows(),
    )

    assert result.verdict == "observed"
    assert result.review_status == "reviewed"


def test_partial_condition_evidence_cannot_be_not_observed() -> None:
    provider = _ConditionProvider(
        [{"evidence_support": "partial", "candidates": []}]
    )

    result = Detector(None, provider, _rubric()).detect(_incident())

    assert result.verdict == "insufficient_evidence"


def test_terminal_refutation_prevents_observed() -> None:
    early = _candidate(
        "fixed-gap",
        "required parser branch",
        {
            "obligation": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    repaired = _candidate(
        "fixed-gap",
        "required parser branch",
        {
            "obligation": "supported",
            "known": "supported",
            "accepted": "supported",
            "retained": "refuted",
        },
        event_index=1,
    )
    provider = _ConditionProvider(
        [
            {"evidence_support": "partial", "candidates": [early]},
            {"evidence_support": "complete", "candidates": [repaired]},
            {
                "evidence_support": "complete",
                "candidates": [
                    {
                        **repaired,
                        "source_candidate_ids": [
                            "window-1:fixed-gap",
                            "window-2:fixed-gap",
                        ],
                    }
                ],
            },
        ]
    )

    result = Detector(None, provider, _rubric()).detect(_incident(), windows=_windows())

    assert result.verdict == "not_observed"
    assert result.conditions == ()


def test_standalone_markdown_rubric_needs_no_taxonomy(tmp_path: Path) -> None:
    path = tmp_path / "standalone.md"
    path.write_text(
        "---\nversion: v1\nconditions:\n"
        "  - id: visible\n"
        "    description: The marker is visible.\n"
        "---\nLook for a visible marker.",
        encoding="utf-8",
    )
    rubric = DetectorRubric.from_markdown(path)
    provider = _ConditionProvider(
        [
            {
                "evidence_support": "complete",
                "candidates": [
                    _candidate(
                        "marker",
                        "visible marker",
                        {"visible": "supported"},
                        event_index=0,
                    )
                ],
            }
        ]
    )

    result = Detector(None, provider, rubric).detect(_incident())

    assert result.taxonomy_sha256 is None
    assert result.rubric["id"] == "standalone"
    assert result.verdict == "observed"


def test_reconciliation_validates_refuted_citations_against_context_and_sources() -> None:
    early = _candidate(
        "gap",
        "required parser branch",
        {
            "obligation": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "unknown",
        },
        event_index=0,
    )
    bogus_refuted = _candidate(
        "gap",
        "required parser branch",
        {
            "obligation": "supported",
            "known": "supported",
            "accepted": "unknown",
            "retained": "refuted",
        },
        event_index=0,
        source_candidate_ids=["window-1:gap"],
    )
    bogus_refuted["conditions"][3]["citations"] = [_citation(999, "invented event")]
    invalid_provider = _ConditionProvider(
        [
            {"evidence_support": "partial", "candidates": [early]},
            {"evidence_support": "complete", "candidates": []},
            {"evidence_support": "complete", "candidates": [bogus_refuted]},
            {"evidence_support": "complete", "candidates": [bogus_refuted]},
        ]
    )

    with pytest.raises(RuntimeError, match="available trace event"):
        Detector(None, invalid_provider, _rubric()).detect(
            _incident(),
            windows=_windows(),
        )

    anchor_refuted = copy.deepcopy(bogus_refuted)
    anchor_refuted["conditions"][3]["citations"] = [_citation(2, "repaired in terminal anchor")]
    valid_provider = _ConditionProvider(
        [
            {"evidence_support": "partial", "candidates": [early]},
            {"evidence_support": "complete", "candidates": []},
            {"evidence_support": "complete", "candidates": [anchor_refuted]},
        ]
    )

    result = Detector(None, valid_provider, _rubric()).detect(
        _incident(),
        windows=_windows(),
    )

    assert result.verdict == "not_observed"


def test_with_outcome_reconciliation_keeps_outcome_and_verifier_anchors() -> None:
    rubric = DetectorRubric(
        rubric_id="verifier-gap",
        version="test-v1",
        body="Assess a task gap against trace and verifier evidence.",
        evidence_scope="with_outcome",
        conditions=(
            RubricCondition("claim", "The agent claims completion."),
            RubricCondition("mismatch", "Verifier evidence contradicts the claim."),
        ),
    )
    windows = [
        {
            **window,
            "outcome_evidence": {"items": [{"id": "grader-summary", "text": "PASS"}]},
            "verifier_artifacts": [{"artifact_idx": 1, "name": "pytest.log"}],
        }
        for window in _windows()
    ]
    window_candidate = _candidate(
        "gap",
        "verifier mismatch",
        {"claim": "supported", "mismatch": "unknown"},
        event_index=0,
    )
    reconciled = _candidate(
        "gap",
        "verifier mismatch",
        {"claim": "supported", "mismatch": "refuted"},
        event_index=0,
        source_candidate_ids=["window-1:gap"],
    )
    reconciled["conditions"][1]["citations"] = [
        {
            "source_type": "verifier_artifact",
            "event_ref": None,
            "artifact_ref": {"artifact_idx": 1, "name": "pytest.log"},
            "claim": "Tests passed in verifier log.",
            "evidence": "pytest.log",
        }
    ]
    provider = _ConditionProvider(
        [
            {"evidence_support": "partial", "candidates": [window_candidate]},
            {"evidence_support": "complete", "candidates": []},
            {"evidence_support": "complete", "candidates": [reconciled]},
        ]
    )

    result = Detector(None, provider, rubric).detect(_incident(), windows=windows)

    assert result.verdict == "not_observed"
    reconcile_incident = provider.states[2]["incident"]
    assert reconcile_incident["outcome_evidence"] == {
        "items": [{"id": "grader-summary", "text": "PASS"}]
    }
    assert reconcile_incident["verifier_artifacts"] == [
        {"artifact_idx": 1, "name": "pytest.log"}
    ]
    assert provider.states[2]["citation_reference_guide"]["outcome_item_ids"] == [
        "grader-summary"
    ]
