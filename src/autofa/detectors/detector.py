# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent detectors initially built from taxonomy leaves."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import asdict, dataclass
from typing import Any, Literal

from autofa.judge_evaluation import evaluate_with_artifacts
from autofa.taxonomy.classifier import (
    available_references,
    incident_identity,
    structured_answer,
    validate_evidence_references,
    window_incident,
)
from autofa.taxonomy.providers import (
    DecisionProvider,
    ProviderError,
    effective_reasoning_effort,
    provider_configuration_sha256,
)
from autofa.taxonomy.schema import Taxonomy, TaxonomyError, TaxonomyNode

from .evidence import project_detector_evidence
from .judge_guidance import (
    ANSWER_CORRECTION_INSTRUCTIONS,
    CANDIDATE_SCHEMA,
    CITATION_REFERENCE_GUIDE_INSTRUCTIONS,
    CONDITIONED_WINDOW_POLICY,
    DETECTOR_POLICY,
    DETECTOR_RECONCILIATION_POLICY,
    DETECTOR_REVIEW_POLICY,
    DETECTOR_WINDOW_POLICY,
    OBSERVATION_SCHEMA,
    UNCONDITIONED_WINDOW_POLICY,
    detector_questions,
    judge_instructions,
)
from .rubric import DetectorRubric

DetectionVerdict = Literal["observed", "not_observed", "insufficient_evidence"]
_VERDICTS = ("observed", "not_observed", "insufficient_evidence")
_EVIDENCE_SUPPORT = ("complete", "partial", "insufficient")
_CONDITION_STATUSES = ("supported", "refuted", "unknown")


class DetectorReviewError(RuntimeError):
    """A configured detector review failed after a first-pass verdict existed."""

    def __init__(self, message: str, *, analysis: dict[str, Any]) -> None:
        super().__init__(message)
        self.analysis = analysis


DETECTOR_PROTOCOL_VERSION = "autofa.rubric-detector.v1"


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class DetectionResult:
    """One detector observation result with its evidence trail."""

    incident_id: str
    incident_sha256: str
    evidence_sha256: str
    taxonomy_id: str | None
    taxonomy_name: str | None
    taxonomy_version: str | None
    taxonomy_sha256: str | None
    rubric: dict[str, Any]
    verdict: DetectionVerdict
    rationale: str
    evidence_support: str
    citations: tuple[dict[str, Any], ...]
    first_pass: dict[str, Any]
    second_pass: dict[str, Any]
    model: str
    provider_calls: int
    usage: dict[str, int]
    windowed: bool
    window_count: int
    window_receipts: tuple[dict[str, Any], ...]
    asset_evidence: tuple[dict[str, Any], ...]
    conditions: tuple[dict[str, Any], ...] = ()
    candidates: tuple[dict[str, Any], ...] = ()
    reconciliation: dict[str, Any] | None = None
    review_status: str = "screened_only"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_leaf(taxonomy: Taxonomy, value: str) -> TaxonomyNode:
    """Resolve one leaf by id, code, or full label."""
    nodes = list(taxonomy.walk())
    matches = [node for node in nodes if value in {node.id, node.code}]
    if not matches:
        normalized = value.strip().casefold()
        matches = [node for node in nodes if node.label.strip().casefold() == normalized]
    if not matches:
        raise TaxonomyError(f"unknown taxonomy leaf: {value}")
    if len(matches) > 1:
        choices = ", ".join(node.code or node.id for node in matches)
        raise TaxonomyError(f"ambiguous taxonomy leaf label {value!r}; use one of: {choices}")
    node = matches[0]
    if not node.is_leaf:
        raise TaxonomyError(f"taxonomy node {value!r} is a parent; choose a leaf")
    return node


def check_observation(verdict: object, support: object, citations: list[Any]) -> None:
    """Reject a verdict whose evidence support or citations contradict it."""
    if verdict not in _VERDICTS:
        raise ProviderError("detector judge returned an invalid observation verdict")
    if support not in _EVIDENCE_SUPPORT:
        raise ProviderError("detector evidence_support is invalid")
    if verdict == "observed" and not citations:
        raise ProviderError("an observed detector verdict requires a citation")
    if verdict == "insufficient_evidence" and support == "complete":
        raise ProviderError("insufficient_evidence requires incomplete evidence support")
    if verdict == "not_observed" and support != "complete":
        raise ProviderError("not_observed requires complete evidence support")


def derive_condition_verdict(
    candidates: list[dict[str, Any]],
    support: str,
) -> tuple[DetectionVerdict, dict[str, Any] | None]:
    """Derive a conditioned verdict from validated per-candidate condition statuses."""
    selected = next(
        (
            candidate
            for candidate in candidates
            if all(
                condition["status"] == "supported"
                for condition in candidate["conditions"]
            )
        ),
        None,
    )
    if selected is not None:
        return "observed", selected
    if support != "complete" or any(
        not any(
            condition["status"] == "refuted"
            for condition in candidate["conditions"]
        )
        and any(
            condition["status"] == "unknown"
            for condition in candidate["conditions"]
        )
        for candidate in candidates
    ):
        return "insufficient_evidence", None
    return "not_observed", None


def _citation_reference_guide(evidence: Any) -> dict[str, Any]:
    """List the exact source identities a detector citation may use."""
    event_indexes, event_refs, artifacts, outcome_ids = available_references(evidence)
    return {
        "instructions": CITATION_REFERENCE_GUIDE_INSTRUCTIONS,
        "primary_event_indexes": sorted(event_indexes),
        "auxiliary_event_refs": [
            {"lane": lane, "event_idx": event_idx}
            for lane, event_idx in sorted(event_refs)
            if lane
        ],
        "artifacts": [
            {"artifact_idx": artifact_idx, "names": sorted(names)}
            for artifact_idx, names in sorted(artifacts.items())
        ],
        "outcome_item_ids": sorted(outcome_ids),
    }


def _judge_windows(
    evidence: list[tuple[dict[str, Any], dict[str, Any]]],
    judge_window: Any,
    workers: int,
) -> list[dict[str, Any]]:
    """Judge windows in order and retain completed receipts when review fails."""
    receipts: list[dict[str, Any]] = []
    if workers == 1:
        for item in evidence:
            try:
                receipts.append(judge_window(item))
            except DetectorReviewError as exc:
                _retain_failed_window_receipts(exc, receipts)
                raise
        return receipts

    first_error: DetectorReviewError | None = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(copy_context().run, judge_window, item) for item in evidence]
        for future in futures:
            try:
                receipts.append(future.result())
            except DetectorReviewError as exc:
                first_error = first_error or exc
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
    if first_error is not None:
        _retain_failed_window_receipts(first_error, receipts)
        raise first_error
    return receipts


def _retain_failed_window_receipts(
    error: DetectorReviewError,
    completed: list[dict[str, Any]],
) -> None:
    failed = {
        "window": dict(error.analysis.get("window") or {}),
        "first_pass": dict(error.analysis.get("first_pass") or {}),
        "second_pass": dict(error.analysis.get("second_pass") or {}),
    }
    receipts = [*completed, failed]
    error.analysis["window_receipts"] = receipts
    error.analysis["first_pass"] = {
        "method": "llm",
        "status": "completed",
        "windows": [
            dict(receipt.get("first_pass") or {})
            for receipt in receipts
        ],
    }
    usage: Counter[str] = Counter(error.analysis.get("usage") or {})
    for receipt in completed:
        usage.update(receipt.get("usage") or {})
    error.analysis["usage"] = dict(usage)
    error.analysis["provider_calls"] = int(error.analysis.get("provider_calls") or 0) + sum(
        int(receipt.get("provider_calls") or 0) for receipt in completed
    )


class Detector:
    """Judge one rubric independently of rollout outcome and other detectors."""

    def __init__(
        self,
        taxonomy: Taxonomy | None,
        provider: DecisionProvider,
        rubric: DetectorRubric,
        *,
        second_pass: Literal["off", "llm", "agentic"] = "off",
        review_on: Literal["all", "flagged"] = "all",
        agentic_reviewer: Any | None = None,
        window_workers: int = 1,
    ) -> None:
        if second_pass not in {"off", "llm", "agentic"}:
            raise ValueError("detector second_pass must be off, llm, or agentic")
        if review_on not in {"all", "flagged"}:
            raise ValueError("detector review_on must be all or flagged")
        if second_pass == "agentic" and agentic_reviewer is None:
            raise ValueError("agentic second pass requires an agentic reviewer")
        if second_pass != "agentic" and agentic_reviewer is not None:
            raise ValueError("agentic reviewer is only valid for an agentic second pass")
        if window_workers < 1:
            raise ValueError("detector window_workers must be at least 1")
        if taxonomy is not None:
            if rubric.leaf_id is not None:
                leaf = resolve_leaf(taxonomy, rubric.leaf_id)
                if (leaf.code or leaf.id) != rubric.leaf_code:
                    raise ValueError("detector rubric leaf does not match the taxonomy")
            if (
                rubric.taxonomy_sha256 is not None
                and rubric.taxonomy_sha256 != taxonomy.content_sha256
            ):
                raise ValueError("detector rubric taxonomy hash does not match the taxonomy")
        elif rubric.taxonomy_sha256 is not None:
            raise ValueError("taxonomy-bound detector rubric requires a taxonomy")
        self.taxonomy = taxonomy
        self.provider = provider
        self.rubric = rubric
        self.second_pass = second_pass
        self.review_on = review_on
        self.agentic_reviewer = agentic_reviewer
        self.window_workers = window_workers

    def judge(self) -> dict[str, Any]:
        """Judge settings recorded with each verdict; the hash keys resume."""
        provider = self.provider
        provider_sha256 = provider_configuration_sha256(provider)
        configuration = {
            "protocol": DETECTOR_PROTOCOL_VERSION,
            "workflow": "detector_observation",
            "first_pass": "llm",
            "second_pass": self.second_pass,
            "review_on": self.review_on,
            "evidence_scope": self.rubric.evidence_scope,
            "condition_ids": [condition.id for condition in self.rubric.conditions],
            "agentic_reviewer_configuration_sha256": (
                self.agentic_reviewer.judge()["configuration_sha256"]
                if self.agentic_reviewer is not None
                else None
            ),
            "provider_configuration_sha256": provider_sha256,
            "detector_policy_sha256": hashlib.sha256(
                DETECTOR_POLICY.encode("utf-8")
            ).hexdigest(),
            "review_policy_sha256": (
                hashlib.sha256(DETECTOR_REVIEW_POLICY.encode("utf-8")).hexdigest()
                if self.second_pass == "llm"
                else None
            ),
            "window_policy_sha256": hashlib.sha256(
                (
                    DETECTOR_WINDOW_POLICY
                    + UNCONDITIONED_WINDOW_POLICY
                    + CONDITIONED_WINDOW_POLICY
                ).encode("utf-8")
            ).hexdigest(),
            "reconciliation_policy_sha256": (
                hashlib.sha256(
                    DETECTOR_RECONCILIATION_POLICY.encode("utf-8")
                ).hexdigest()
                if self.rubric.conditions and self.second_pass != "agentic"
                else None
            ),
            "observation_schema_sha256": _json_sha256(OBSERVATION_SCHEMA),
            "candidate_schema_sha256": _json_sha256(CANDIDATE_SCHEMA),
        }
        encoded = json.dumps(
            configuration,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        endpoint = getattr(provider, "endpoint", None)
        return {
            "provider": "chat",
            "requested_model": getattr(provider, "model", None),
            "api": getattr(provider, "api", None),
            "configuration_sha256": hashlib.sha256(encoded).hexdigest(),
            "provider_configuration_sha256": provider_sha256,
            "reasoning_effort": effective_reasoning_effort(provider),
            "first_pass": "llm",
            "second_pass": self.second_pass,
            "review_on": self.review_on,
            "evidence_scope": self.rubric.evidence_scope,
            "protocol": DETECTOR_PROTOCOL_VERSION,
            **({"base_url": endpoint} if isinstance(endpoint, str) and endpoint else {}),
        }

    def detect(
        self,
        incident: dict[str, Any],
        *,
        windows: list[dict[str, Any]] | None = None,
        artifact_source: dict[str, Any] | None = None,
        max_serialized_characters: int | None = None,
    ) -> DetectionResult:
        """Detect the configured leaf over one incident or all of its trace windows."""
        scoped = project_detector_evidence(
            incident,
            windows,
            artifact_source,
            scope=self.rubric.evidence_scope,
            max_serialized_characters=max_serialized_characters,
        )
        incident = scoped.incident
        windows = scoped.windows
        artifact_source = scoped.artifact_source
        incident_id, incident_sha256 = incident_identity(incident)
        evidence = (
            [(window_incident(incident, window), window.get("window") or {}) for window in windows]
            if windows
            else [(incident, {})]
        )
        def judge_window(item: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
            return self._judge_one(
                item[0],
                window=item[1],
                window_count=len(windows),
                artifact_source=artifact_source,
            )

        workers = min(self.window_workers, len(evidence))
        receipts = _judge_windows(evidence, judge_window, workers)
        reconciliation: dict[str, Any] | None = None
        if (
            self.rubric.conditions
            and len(receipts) > 1
            and self.second_pass != "agentic"
            and any(receipt.get("candidates") for receipt in receipts)
        ):
            reconciliation = self._reconcile_windows(
                incident,
                receipts,
                windows,
                artifact_source=artifact_source,
            )
            selected = reconciliation
            verdict = reconciliation["verdict"]
        else:
            selected = next(
                (receipt for receipt in receipts if receipt["verdict"] == "observed"),
                next(
                    (
                        receipt
                        for receipt in receipts
                        if receipt["verdict"] == "insufficient_evidence"
                    ),
                    receipts[0],
                ),
            )
            verdict = (
                "observed"
                if any(receipt["verdict"] == "observed" for receipt in receipts)
                else (
                    "insufficient_evidence"
                    if any(
                        receipt["verdict"] == "insufficient_evidence"
                        for receipt in receipts
                    )
                    else "not_observed"
                )
            )
        usage: Counter[str] = Counter()
        for receipt in receipts:
            usage.update(receipt.get("usage") or {})
        if reconciliation is not None:
            usage.update(reconciliation.get("usage") or {})
        first_pass = {
            "method": "llm",
            "status": "completed",
            "windows": [dict(receipt["first_pass"]) for receipt in receipts],
        }
        second_windows = [
            dict(receipt["second_pass"])
            for receipt in receipts
            if receipt["second_pass"].get("status") != "skipped"
        ]
        second_pass = (
            {
                "method": "llm",
                "status": "completed",
                "windows": second_windows,
            }
            if second_windows
            else {
                "method": self.second_pass,
                "status": "skipped",
                **(
                    {"reason": "screen_not_flagged"}
                    if self.second_pass != "off"
                    else {}
                ),
            }
        )
        agentic_review: dict[str, Any] | None = None
        pre_agentic_verdict = verdict
        reviewer = self.agentic_reviewer
        if (
            self.second_pass == "agentic"
            and reviewer is not None
            and self._should_review(selected, receipts)
        ):
            first_pass["aggregate"] = {
                "verdict": verdict,
                "rationale": selected["rationale"],
                "evidence_support": selected["evidence_support"],
                "citations": list(selected["citations"]),
                "candidates": list(selected.get("candidates") or []),
                "conditions": list(selected.get("conditions") or []),
            }
            try:
                review = reviewer.review_scoped(
                    incident,
                    first_pass=first_pass,
                    windows=windows,
                    artifact_source=artifact_source,
                )
            except Exception as exc:
                raise DetectorReviewError(
                    f"agentic detector review failed: {exc}",
                    analysis={
                        "incident_id": incident_id,
                        "incident_sha256": incident_sha256,
                        "evidence_sha256": scoped.sha256,
                        "rubric": self.rubric.to_dict(),
                        "verdict": verdict,
                        "rationale": str(selected["rationale"]),
                        "evidence_support": str(selected["evidence_support"]),
                        "citations": list(selected["citations"]),
                        "first_pass": first_pass,
                        "second_pass": {
                            "method": "agentic",
                            "status": "failed",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                        "windowed": bool(windows),
                        "window_count": len(windows) if windows else 1,
                        "window_receipts": receipts,
                        "conditions": list(selected.get("conditions") or []),
                        "candidates": list(selected.get("candidates") or []),
                        "review_status": "review_failed",
                        "provider_calls": sum(
                            int(receipt["provider_calls"]) for receipt in receipts
                        ),
                        "usage": dict(usage),
                    },
                ) from exc
            agentic_review = review
            selected = review
            verdict = review["verdict"]
            usage.update(review.get("usage") or {})
            second_pass = {
                key: value
                for key, value in review.items()
                if key not in {"receipts"}
            }
            reconciliation = {
                "method": "agentic_rollout_reconciliation",
                "status": "completed",
                "receipts": review["receipts"],
            }
        provider_calls = (
            sum(int(receipt["provider_calls"]) for receipt in receipts)
            + int((reconciliation or {}).get("provider_calls") or 0)
            + int((agentic_review or {}).get("provider_calls") or 0)
        )
        reviewed = agentic_review is not None or bool(second_windows)
        review_disagreed = (
            verdict != pre_agentic_verdict
            if agentic_review is not None
            else any(
                receipt["second_pass"].get("status") == "completed"
                and receipt["second_pass"].get("verdict")
                != receipt["first_pass"].get("verdict")
                for receipt in receipts
            )
        )
        review_status = (
            "review_disagreed"
            if reviewed and review_disagreed
            else "reviewed"
            if reviewed
            else "screened_only"
        )
        return DetectionResult(
            incident_id=incident_id,
            incident_sha256=incident_sha256,
            evidence_sha256=scoped.sha256,
            taxonomy_id=self.taxonomy.taxonomy_id if self.taxonomy is not None else None,
            taxonomy_name=self.taxonomy.name if self.taxonomy is not None else None,
            taxonomy_version=self.taxonomy.version if self.taxonomy is not None else None,
            taxonomy_sha256=(
                self.taxonomy.content_sha256 if self.taxonomy is not None else None
            ),
            rubric=self.rubric.to_dict(),
            verdict=verdict,
            rationale=str(selected["rationale"]),
            evidence_support=str(selected["evidence_support"]),
            citations=tuple(selected["citations"]),
            first_pass=first_pass,
            second_pass=second_pass,
            model=str(selected["model"]),
            provider_calls=provider_calls,
            usage=dict(usage),
            windowed=bool(windows),
            window_count=len(windows) if windows else 1,
            window_receipts=tuple(receipts),
            asset_evidence=tuple(
                evidence
                for receipt in (
                    *receipts,
                    *([reconciliation] if reconciliation is not None else ()),
                )
                for evidence in receipt.get("asset_evidence") or ()
            ),
            conditions=tuple(selected.get("conditions") or ()),
            candidates=tuple(selected.get("candidates") or ()),
            reconciliation=(
                {
                    key: value
                    for key, value in reconciliation.items()
                    if key not in {"usage", "asset_evidence"}
                }
                if reconciliation is not None
                else None
            ),
            review_status=review_status,
        )

    def _should_review(
        self,
        selected: dict[str, Any],
        receipts: list[dict[str, Any]],
    ) -> bool:
        if self.review_on == "all":
            return True
        return selected["verdict"] != "not_observed" or any(
            receipt.get("candidates") for receipt in receipts
        )

    def _reconcile_windows(
        self,
        incident: dict[str, Any],
        receipts: list[dict[str, Any]],
        windows: list[dict[str, Any]],
        *,
        artifact_source: dict[str, Any] | None,
    ) -> dict[str, Any]:
        window_candidates = [
            {
                "window": receipt["window"],
                "candidates": [
                    {
                        **candidate,
                        "source_candidate_id": (
                            f"window-{index + 1}:{candidate['candidate_id']}"
                        ),
                    }
                    for candidate in receipt.get("candidates") or []
                ],
            }
            for index, receipt in enumerate(receipts)
        ]
        context = _reconciliation_context(incident, windows)
        state = {
            "incident": context,
            "detector": {
                "rubric_id": self.rubric.rubric_id,
                "rubric": self.rubric.body,
                "conditions": [
                    condition.to_dict() for condition in self.rubric.conditions
                ],
            },
            "window_candidates": window_candidates,
            "citation_reference_guide": _citation_reference_guide(context),
            "judge_instructions": judge_instructions(reconciliation=True),
        }
        result = self._evaluate_pass(state, artifact_source=artifact_source)
        return {
            **result,
            "method": "llm_rollout_reconciliation",
            "status": "completed",
            "source_window_count": len(receipts),
        }

    def _judge_one(
        self,
        incident: dict[str, Any],
        *,
        window: dict[str, Any],
        window_count: int,
        artifact_source: dict[str, Any] | None,
    ) -> dict[str, Any]:
        windowed = window_count > 1
        conditioned = bool(self.rubric.conditions)
        state: dict[str, Any] = {
            "incident": incident,
            "detector": {
                "rubric_id": self.rubric.rubric_id,
                "leaf_id": self.rubric.leaf_id,
                "leaf_code": self.rubric.leaf_code,
                "leaf_label": self.rubric.leaf_label,
                "rubric": self.rubric.body,
                "conditions": [
                    condition.to_dict() for condition in self.rubric.conditions
                ],
            },
            "citation_reference_guide": _citation_reference_guide(incident),
            "judge_instructions": judge_instructions(
                windowed=windowed,
                conditioned=conditioned,
            ),
        }
        if windowed:
            state["window_context"] = {
                "window_number": int(window.get("index", 0)) + 1,
                "window_count": window_count,
                "start_event_idx": window.get("start_event_idx"),
                "end_event_idx": window.get("end_event_idx"),
            }
        first = self._evaluate_pass(
            state,
            artifact_source=artifact_source,
        )
        final = first
        second: dict[str, Any] = {
            "method": "off",
            "status": "skipped",
        }
        provider_calls = int(first["provider_calls"])
        usage: Counter[str] = Counter(first.get("usage") or {})
        asset_evidence = list(first.get("asset_evidence") or ())

        if self.second_pass == "llm" and (
            self.review_on == "all"
            or first["verdict"] != "not_observed"
            or bool(first.get("candidates"))
        ):
            review_state = {
                **state,
                "judge_instructions": judge_instructions(
                    windowed=windowed,
                    conditioned=conditioned,
                    review=True,
                ),
                "first_pass": _pass_receipt(first, method="llm"),
            }
            try:
                reviewed = self._evaluate_pass(
                    review_state,
                    artifact_source=artifact_source,
                )
            except Exception as exc:
                raise DetectorReviewError(
                    f"LLM detector review failed: {exc}",
                    analysis={
                        "window": dict(window),
                        "first_pass": _pass_receipt(first, method="llm"),
                        "second_pass": {
                            "method": "llm",
                            "status": "failed",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                        "review_status": "review_failed",
                        "provider_calls": int(first["provider_calls"]),
                        "usage": dict(first.get("usage") or {}),
                        "citations": list(first["citations"]),
                        "candidates": list(first.get("candidates") or []),
                        "conditions": list(first.get("conditions") or []),
                    },
                ) from exc
            final = reviewed
            provider_calls += int(reviewed["provider_calls"])
            usage.update(reviewed.get("usage") or {})
            asset_evidence.extend(reviewed.get("asset_evidence") or ())
            second = _pass_receipt(reviewed, method="llm")

        return {
            "window": dict(window),
            **{
                key: final[key]
                for key in (
                    "verdict",
                    "rationale",
                    "evidence_support",
                    "citations",
                    "model",
                )
            },
            "candidates": list(final.get("candidates") or []),
            "conditions": list(final.get("conditions") or []),
            "usage": dict(usage),
            "provider_calls": provider_calls,
            "asset_evidence": asset_evidence,
            "first_pass": _pass_receipt(first, method="llm"),
            "second_pass": second,
        }

    def _evaluate_pass(
        self,
        state: dict[str, Any],
        *,
        artifact_source: dict[str, Any] | None,
    ) -> dict[str, Any]:
        questions = detector_questions(conditioned=bool(self.rubric.conditions))
        usage: Counter[str] = Counter()
        all_asset_evidence: list[dict[str, Any]] = []
        total_provider_calls = 0
        evaluation_state = state
        for validation_attempt in range(2):
            response, asset_evidence, provider_calls = evaluate_with_artifacts(
                self.provider,
                state=evaluation_state,
                questions=questions,
                artifact_source=artifact_source,
            )
            usage.update(response.usage)
            all_asset_evidence.extend(asset_evidence)
            total_provider_calls += provider_calls
            try:
                if self.rubric.conditions:
                    result = self._condition_result(response.answers, state)
                    return {
                        **result,
                        "model": response.model,
                        "usage": dict(usage),
                        "provider_calls": total_provider_calls,
                        "asset_evidence": all_asset_evidence,
                    }
                answer = response.answers.get("observation")
                if not isinstance(answer, dict) or answer.get("choice") not in _VERDICTS:
                    raise ProviderError("detector judge returned an invalid observation verdict")
                evidence = structured_answer(response.answers, "evidence")
                citations = evidence.get("citations")
                support = evidence.get("evidence_support")
                if not isinstance(citations, list) or any(
                    not isinstance(citation, dict) for citation in citations
                ):
                    raise ProviderError("detector evidence citations must be a list of objects")
                verdict = str(answer["choice"])
                submitted_verdict = verdict
                if verdict == "not_observed" and support != "complete":
                    verdict = "insufficient_evidence"
                check_observation(verdict, support, citations)
                validate_evidence_references({"citations": citations}, state)
            except ProviderError as exc:
                if validation_attempt:
                    raise
                evaluation_state = {
                    **state,
                    "answer_correction": {
                        "validation_error": str(exc),
                        "previous_answers": response.answers,
                        "instructions": ANSWER_CORRECTION_INSTRUCTIONS,
                    },
                }
                continue
            return {
                "verdict": verdict,
                "rationale": (
                    str(answer["rationale"])
                    if verdict == submitted_verdict
                    else f"Evidence support is {support}; no definitive verdict is recorded."
                ),
                "evidence_support": support,
                "citations": citations,
                "model": response.model,
                "usage": dict(usage),
                "provider_calls": total_provider_calls,
                "asset_evidence": all_asset_evidence,
            }
        raise AssertionError("detector validation loop did not return or raise")

    def _condition_result(
        self,
        answers: dict[str, dict[str, Any]],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        evidence = structured_answer(answers, "candidate_evidence")
        support = evidence.get("evidence_support")
        if support not in _EVIDENCE_SUPPORT:
            raise ProviderError("detector evidence_support is invalid")
        raw_candidates = evidence.get("candidates")
        if not isinstance(raw_candidates, list) or any(
            not isinstance(candidate, dict) for candidate in raw_candidates
        ):
            raise ProviderError("detector candidates must be a list of objects")
        candidates = [
            self._validate_candidate(candidate, state, index)
            for index, candidate in enumerate(raw_candidates)
        ]
        candidate_ids = [candidate["candidate_id"] for candidate in candidates]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ProviderError("detector candidate ids must be unique within one pass")
        verdict, selected = derive_condition_verdict(candidates, support)
        citations = (
            [
                citation
                for condition in selected["conditions"]
                for citation in condition["citations"]
            ]
            if selected is not None
            else []
        )
        rationale = (
            f"All required conditions support candidate {selected['candidate_id']}: "
            f"{selected['gap']}"
            if selected is not None
            else (
                "Candidate evidence is incomplete."
                if verdict == "insufficient_evidence"
                else "No coherent candidate satisfies every required condition."
            )
        )
        return {
            "verdict": verdict,
            "rationale": rationale,
            "evidence_support": support,
            "citations": citations,
            "candidates": candidates,
            "conditions": selected["conditions"] if selected is not None else [],
        }

    def _validate_candidate(
        self,
        candidate: dict[str, Any],
        state: dict[str, Any],
        index: int,
    ) -> dict[str, Any]:
        candidate_id = candidate.get("candidate_id")
        gap = candidate.get("gap")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ProviderError(f"detector candidate {index} has no nonblank candidate_id")
        if not isinstance(gap, str) or not gap.strip():
            raise ProviderError(f"detector candidate {candidate_id!r} has no concrete gap")
        source_candidate_ids = candidate.get("source_candidate_ids", [])
        if not isinstance(source_candidate_ids, list) or any(
            not isinstance(source_id, str) or not source_id
            for source_id in source_candidate_ids
        ):
            raise ProviderError(
                f"detector candidate {candidate_id!r} has invalid source_candidate_ids"
            )
        source_candidates = _source_candidates(state)
        reconciling = isinstance(state.get("window_candidates"), list)
        if reconciling:
            if not source_candidate_ids:
                raise ProviderError(
                    f"reconciled candidate {candidate_id!r} requires source_candidate_ids"
                )
            unknown = sorted(set(source_candidate_ids) - set(source_candidates))
            if unknown:
                raise ProviderError(
                    f"reconciled candidate {candidate_id!r} has unknown sources: {unknown}"
                )
        elif source_candidate_ids:
            raise ProviderError(
                f"window candidate {candidate_id!r} cannot declare source candidates"
            )
        raw_conditions = candidate.get("conditions")
        if not isinstance(raw_conditions, list) or any(
            not isinstance(condition, dict) for condition in raw_conditions
        ):
            raise ProviderError(f"detector candidate {candidate_id!r} conditions are invalid")
        by_id: dict[str, dict[str, Any]] = {}
        expected_ids = [condition.id for condition in self.rubric.conditions]
        for assessment in raw_conditions:
            condition_id = assessment.get("condition_id")
            if condition_id not in expected_ids or condition_id in by_id:
                raise ProviderError(
                    f"detector candidate {candidate_id!r} has invalid condition id "
                    f"{condition_id!r}"
                )
            status = assessment.get("status")
            rationale = assessment.get("rationale")
            citations = assessment.get("citations")
            if status not in _CONDITION_STATUSES:
                raise ProviderError(
                    f"detector condition {condition_id!r} has invalid status {status!r}"
                )
            if not isinstance(rationale, str) or not rationale.strip():
                raise ProviderError(
                    f"detector condition {condition_id!r} requires a rationale"
                )
            if not isinstance(citations, list) or any(
                not isinstance(citation, dict) for citation in citations
            ):
                raise ProviderError(
                    f"detector condition {condition_id!r} citations must be objects"
                )
            if status in {"supported", "refuted"} and not citations:
                raise ProviderError(
                    f"detector condition {condition_id!r} status {status} requires a citation"
                )
            if not reconciling:
                validate_evidence_references({"citations": citations}, state)
            elif status == "supported":
                _validate_source_witnesses(
                    candidate_id=str(candidate_id),
                    condition_id=str(condition_id),
                    citations=citations,
                    source_candidate_ids=source_candidate_ids,
                    source_candidates=source_candidates,
                )
            elif citations:
                linked = _source_citation_identities(
                    source_candidate_ids,
                    source_candidates,
                )
                unlinked = [
                    citation
                    for citation in citations
                    if _citation_identity(citation) not in linked
                ]
                if unlinked:
                    validate_evidence_references({"citations": unlinked}, state)
            by_id[str(condition_id)] = {
                "condition_id": condition_id,
                "status": status,
                "rationale": rationale.strip(),
                "citations": citations,
            }
        if set(by_id) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(by_id))
            raise ProviderError(
                f"detector candidate {candidate_id!r} is missing conditions: {missing}"
            )
        return {
            "candidate_id": candidate_id.strip(),
            "gap": gap.strip(),
            "source_candidate_ids": list(source_candidate_ids),
            "conditions": [by_id[condition_id] for condition_id in expected_ids],
        }


def _reconciliation_context(
    incident: dict[str, Any],
    windows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Keep rollout anchors needed for reconciliation without resending the full trace."""
    context = {key: value for key, value in incident.items() if key != "evidence"}
    for field in (
        "task_anchor",
        "terminal_anchor",
        "candidate_output_artifacts",
        "verifier_artifacts",
    ):
        values = [
            item
            for window in windows
            for item in (window.get(field) or [])
            if isinstance(item, dict)
        ]
        seen: set[str] = set()
        unique = []
        for item in values:
            identity = json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            if identity not in seen:
                seen.add(identity)
                unique.append(item)
        if unique:
            context[field] = unique
    for window in windows:
        outcome = window.get("outcome_evidence")
        if isinstance(outcome, dict) and outcome:
            context["outcome_evidence"] = outcome
            break
    return context


def _source_candidates(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    groups = state.get("window_candidates")
    if not isinstance(groups, list):
        return {}
    return {
        source_id: candidate
        for group in groups
        if isinstance(group, dict)
        for candidate in group.get("candidates") or []
        if isinstance(candidate, dict)
        for source_id in [candidate.get("source_candidate_id")]
        if isinstance(source_id, str) and source_id
    }


def _source_citation_identities(
    source_candidate_ids: list[str],
    source_candidates: dict[str, dict[str, Any]],
    *,
    condition_id: str | None = None,
    status: str | None = None,
) -> set[str]:
    return {
        _citation_identity(citation)
        for source_id in source_candidate_ids
        for condition in source_candidates[source_id].get("conditions") or []
        if isinstance(condition, dict)
        and (condition_id is None or condition.get("condition_id") == condition_id)
        and (status is None or condition.get("status") == status)
        for citation in condition.get("citations") or []
        if isinstance(citation, dict)
    }


def _validate_source_witnesses(
    *,
    candidate_id: str,
    condition_id: str,
    citations: list[dict[str, Any]],
    source_candidate_ids: list[str],
    source_candidates: dict[str, dict[str, Any]],
) -> None:
    source_citations = _source_citation_identities(
        source_candidate_ids,
        source_candidates,
        condition_id=condition_id,
        status="supported",
    )
    if not source_citations:
        raise ProviderError(
            f"reconciled candidate {candidate_id!r} condition {condition_id!r} "
            "has no linked source witness"
        )
    if any(
        _citation_identity(citation) not in source_citations
        for citation in citations
    ):
        raise ProviderError(
            f"reconciled candidate {candidate_id!r} condition {condition_id!r} "
            "cites evidence outside its linked source witnesses"
        )


def _citation_identity(citation: dict[str, Any]) -> str:
    """Identify cited source evidence independently of judge-authored prose."""
    return json.dumps(
        {
            "source_type": citation.get("source_type"),
            "event_ref": citation.get("event_ref"),
            "artifact_ref": citation.get("artifact_ref"),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _pass_receipt(receipt: dict[str, Any], *, method: str) -> dict[str, Any]:
    """Return the stable, serializable evidence receipt for one detector pass."""
    return {
        "method": method,
        "status": "completed",
        "verdict": receipt["verdict"],
        "rationale": receipt["rationale"],
        "evidence_support": receipt["evidence_support"],
        "citations": list(receipt["citations"]),
        "model": receipt["model"],
        "provider_calls": int(receipt["provider_calls"]),
        "usage": dict(receipt.get("usage") or {}),
        "asset_evidence": list(receipt.get("asset_evidence") or ()),
        "candidates": list(receipt.get("candidates") or ()),
        "conditions": list(receipt.get("conditions") or ()),
    }
