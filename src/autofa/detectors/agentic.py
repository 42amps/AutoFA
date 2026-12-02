# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Detectors judged in the restricted Codex or Claude evidence session."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from autofa.taxonomy.agentic_review import (
    AGENTIC_TOOL_BUDGET_SEMANTICS,
    AgenticClassificationProvider,
    EvidenceBudgetExhausted,
    TaxonomyEvidenceReview,
    json_object_schema,
    run_restricted_session,
)
from autofa.taxonomy.classifier import incident_identity
from autofa.taxonomy.providers import ProviderError
from autofa.taxonomy.schema import Taxonomy

from .detector import (
    _EVIDENCE_SUPPORT,
    _VERDICTS,
    DetectionResult,
    check_observation,
    derive_condition_verdict,
    resolve_leaf,
)
from .evidence import project_detector_evidence
from .judge_guidance import AGENTIC_DETECTOR_INSTRUCTIONS, agentic_detector_prompt
from .rubric import DetectorRubric, RubricCondition

# Classification-only tools; every evidence, trace, artifact and cite tool stays.
_CLASSIFICATION_TOOLS = frozenset(
    {"search_taxonomy", "update_review_status", "review_status", "submit_classification"}
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class DetectorEvidenceReview(TaxonomyEvidenceReview):
    """The taxonomy evidence tools, ending in a detector verdict instead of a classification."""

    detector_conditions: tuple[RubricCondition, ...] = ()

    def specs(self) -> list[tuple[str, str, dict[str, Any], Any]]:
        string = {"type": "string"}
        if self.detector_conditions:
            condition = json_object_schema(
                {
                    "condition_id": {
                        "type": "string",
                        "enum": [item.id for item in self.detector_conditions],
                    },
                    "status": {
                        "type": "string",
                        "enum": ["supported", "refuted", "unknown"],
                    },
                    "rationale": string,
                    "citation_ids": {"type": "array", "items": string},
                },
                ["condition_id", "status", "rationale", "citation_ids"],
            )
            candidate = json_object_schema(
                {
                    "candidate_id": string,
                    "gap": string,
                    "conditions": {"type": "array", "items": condition},
                },
                ["candidate_id", "gap", "conditions"],
            )
            submit = (
                "submit_detection",
                "Submit candidate-specific condition assessments; AutoFA derives the verdict.",
                json_object_schema(
                    {
                        "evidence_support": {
                            "type": "string",
                            "enum": list(_EVIDENCE_SUPPORT),
                        },
                        "candidates": {"type": "array", "items": candidate},
                    },
                    ["evidence_support", "candidates"],
                ),
                self._tracked("submit_detection", self.submit_condition_detection),
            )
        else:
            submit = (
                "submit_detection",
                "Submit the detector verdict once. An observed verdict needs cited evidence.",
                json_object_schema(
                    {
                        "evidence_support": {
                            "type": "string",
                            "enum": list(_EVIDENCE_SUPPORT),
                        },
                        "citation_ids": {"type": "array", "items": string},
                        "verdict": {"type": "string", "enum": list(_VERDICTS)},
                        "rationale": string,
                    },
                    ["evidence_support", "citation_ids", "verdict", "rationale"],
                ),
                self._tracked("submit_detection", self.submit_detection),
            )
        tools = [spec for spec in super().specs() if spec[0] not in _CLASSIFICATION_TOOLS]
        return [*tools, submit]

    def submit_condition_detection(
        self,
        evidence_support: str,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if self.submission is not None:
            raise ValueError("detection was already submitted")
        if evidence_support not in _EVIDENCE_SUPPORT:
            raise ValueError("detector evidence_support is invalid")
        if not isinstance(candidates, list) or any(
            not isinstance(candidate, dict) for candidate in candidates
        ):
            raise ValueError("candidates must be a list of objects")
        expected = [condition.id for condition in self.detector_conditions]
        normalized = [
            self._condition_candidate(candidate, expected, index)
            for index, candidate in enumerate(candidates)
        ]
        ids = [candidate["candidate_id"] for candidate in normalized]
        if len(set(ids)) != len(ids):
            raise ValueError("candidate ids must be unique")
        verdict, selected = derive_condition_verdict(normalized, evidence_support)
        if verdict == "not_observed" and not self._has_inspected_evidence():
            raise ValueError("not_observed requires inspected evidence")
        citations = (
            [
                citation
                for condition in selected["conditions"]
                for citation in condition["citations"]
            ]
            if selected is not None
            else []
        )
        self.submission = {
            "verdict": verdict,
            "rationale": (
                f"All conditions support {selected['candidate_id']}: {selected['gap']}"
                if selected is not None
                else "No coherent candidate satisfies every required condition."
            ),
            "evidence_support": evidence_support,
            "citations": citations,
            "candidates": normalized,
            "conditions": selected["conditions"] if selected is not None else [],
        }
        return self._record(
            "submit_detection",
            {"candidate_ids": ids},
            {"accepted": True, "verdict": verdict},
        )

    def _condition_candidate(
        self,
        candidate: dict[str, Any],
        expected: list[str],
        index: int,
    ) -> dict[str, Any]:
        candidate_id = candidate.get("candidate_id")
        gap = candidate.get("gap")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError(f"candidate {index} requires a nonblank candidate_id")
        if not isinstance(gap, str) or not gap.strip():
            raise ValueError(f"candidate {candidate_id!r} requires a concrete gap")
        conditions = candidate.get("conditions")
        if not isinstance(conditions, list) or any(
            not isinstance(condition, dict) for condition in conditions
        ):
            raise ValueError(f"candidate {candidate_id!r} conditions are invalid")
        by_id: dict[str, dict[str, Any]] = {}
        for assessment in conditions:
            condition_id = assessment.get("condition_id")
            status = assessment.get("status")
            rationale = assessment.get("rationale")
            citation_ids = assessment.get("citation_ids")
            if condition_id not in expected or condition_id in by_id:
                raise ValueError(f"candidate {candidate_id!r} has invalid condition id")
            if status not in {"supported", "refuted", "unknown"}:
                raise ValueError(f"condition {condition_id!r} has invalid status")
            if not isinstance(rationale, str) or not rationale.strip():
                raise ValueError(f"condition {condition_id!r} requires a rationale")
            if not isinstance(citation_ids, list) or any(
                citation_id not in self.citations for citation_id in citation_ids
            ):
                raise ValueError(f"condition {condition_id!r} has invalid citation_ids")
            if status in {"supported", "refuted"} and not citation_ids:
                raise ValueError(f"condition {condition_id!r} status {status} needs a citation")
            by_id[str(condition_id)] = {
                "condition_id": condition_id,
                "status": status,
                "rationale": rationale.strip(),
                "citations": [self.citations[citation_id] for citation_id in citation_ids],
            }
        if set(by_id) != set(expected):
            raise ValueError(f"candidate {candidate_id!r} must assess every condition")
        return {
            "candidate_id": candidate_id.strip(),
            "gap": gap.strip(),
            "conditions": [by_id[condition_id] for condition_id in expected],
        }

    def submit_detection(
        self,
        verdict: str,
        rationale: str,
        evidence_support: str,
        citation_ids: list[str],
    ) -> dict[str, Any]:
        if self.submission is not None:
            raise ValueError("detection was already submitted")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("rationale must be nonempty text")
        if not isinstance(citation_ids, list) or any(
            citation_id not in self.citations for citation_id in citation_ids
        ):
            raise ValueError("citation_ids must reference citations issued by a cite tool")
        citations = [self.citations[citation_id] for citation_id in citation_ids]
        if verdict == "not_observed" and evidence_support != "complete":
            verdict = "insufficient_evidence"
            rationale = (
                f"Evidence support is {evidence_support}; no definitive verdict is recorded."
            )
        try:
            check_observation(verdict, evidence_support, citations)
        except ProviderError as exc:
            raise ValueError(str(exc)) from exc
        if verdict == "not_observed" and not self._has_inspected_evidence():
            raise ValueError("not_observed requires inspected evidence")
        self.submission = {
            "verdict": verdict,
            "rationale": rationale.strip(),
            "evidence_support": evidence_support,
            "citations": citations,
        }
        return self._record(
            "submit_detection",
            {"verdict": verdict, "citation_ids": citation_ids},
            {"accepted": True, "verdict": verdict},
        )

    def _has_inspected_evidence(self) -> bool:
        return bool(
            self.reads
            or self.trace_reads
            or self.resource_reads
            or self.artifact_accesses
        )

    def _charge_evidence_call(self, name: str) -> None:
        if name == "submit_detection":
            return
        try:
            super()._charge_evidence_call(name)
        except EvidenceBudgetExhausted:
            raise EvidenceBudgetExhausted(
                f"Evidence budget spent ({self.max_tool_calls} calls). Cite evidence already "
                "read, then call submit_detection; use insufficient_evidence if it cannot "
                "decide the rubric."
            ) from None


class AgenticDetector:
    """Judge one rubric over a whole rollout with the restricted evidence tools."""

    def __init__(
        self,
        taxonomy: Taxonomy | None,
        provider: AgenticClassificationProvider,
        rubric: DetectorRubric,
    ) -> None:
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

    def judge(self) -> dict[str, Any]:
        """Judge settings recorded with each verdict; the hash keys resume."""
        provider = self.provider
        provider_sha256 = provider.configuration_sha256()
        instructions_sha256 = _sha256(AGENTIC_DETECTOR_INSTRUCTIONS)
        configuration = {
            "protocol": "autofa.rubric-detector.agentic.v1",
            "provider_configuration_sha256": provider_sha256,
            "instructions_sha256": instructions_sha256,
            "evidence_scope": self.rubric.evidence_scope,
            "condition_ids": [condition.id for condition in self.rubric.conditions],
        }
        configuration_sha256 = _sha256(
            json.dumps(configuration, sort_keys=True, separators=(",", ":"))
        )
        return {
            "provider": "agentic",
            "requested_model": provider.model,
            "api": f"{provider.harness}_restricted",
            "configuration_sha256": configuration_sha256,
            "provider_configuration_sha256": provider_sha256,
            "reasoning_effort": provider.effort or "default",
            "first_pass": "agentic",
            "second_pass": "off",
            "review_on": "all",
            "evidence_scope": self.rubric.evidence_scope,
            "instructions_sha256": instructions_sha256,
            "protocol": "autofa.rubric-detector.agentic.v1",
            **(
                {"base_url": provider.endpoint.base_url}
                if provider.endpoint is not None
                else {}
            ),
        }

    def detect(
        self,
        incident: dict[str, Any],
        *,
        windows: list[dict[str, Any]] | None = None,
        artifact_source: dict[str, Any] | None = None,
        max_serialized_characters: int | None = None,
    ) -> DetectionResult:
        """Run one evidence session over the whole rollout and return its verdict."""
        scoped = project_detector_evidence(
            incident,
            windows,
            artifact_source,
            scope=self.rubric.evidence_scope,
            max_serialized_characters=max_serialized_characters,
        )
        incident_id, incident_sha256 = incident_identity(scoped.incident)
        submission, usage, receipt = self._run_session(
            scoped.incident,
            windows=scoped.windows,
            artifact_source=scoped.artifact_source,
            first_pass=None,
            mode="detection",
        )
        provider = self.provider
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
            verdict=submission["verdict"],
            rationale=submission["rationale"],
            evidence_support=submission["evidence_support"],
            citations=tuple(submission["citations"]),
            first_pass={
                "method": "agentic",
                "status": "completed",
                "verdict": submission["verdict"],
                "rationale": submission["rationale"],
                "evidence_support": submission["evidence_support"],
                "citations": list(submission["citations"]),
                "model": provider.model or "default",
                "provider_calls": 1,
                "usage": usage,
                "receipts": receipt,
            },
            second_pass={"method": "off", "status": "skipped"},
            model=provider.model or "default",
            provider_calls=1,
            usage=usage,
            windowed=bool(scoped.windows),
            window_count=len(scoped.windows) if scoped.windows else 1,
            window_receipts=(receipt,),
            asset_evidence=(),
            conditions=tuple(submission.get("conditions") or ()),
            candidates=tuple(submission.get("candidates") or ()),
            reconciliation={
                "method": "agentic_rollout",
                "status": "completed",
            },
            review_status="screened_only",
        )

    def review_scoped(
        self,
        incident: dict[str, Any],
        *,
        first_pass: dict[str, Any],
        windows: list[dict[str, Any]],
        artifact_source: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Review already scope-projected first-pass evidence once at rollout level."""
        submission, usage, receipt = self._run_session(
            incident,
            windows=windows,
            artifact_source=artifact_source,
            first_pass=first_pass,
            mode="detection_review",
        )
        return {
            **submission,
            "method": "agentic",
            "status": "completed",
            "model": self.provider.model or "default",
            "provider_calls": 1,
            "usage": usage,
            "receipts": receipt,
        }

    def _run_session(
        self,
        incident: dict[str, Any],
        *,
        windows: list[dict[str, Any]],
        artifact_source: dict[str, Any] | None,
        first_pass: dict[str, Any] | None,
        mode: str,
    ) -> tuple[dict[str, Any], dict[str, int], dict[str, Any]]:
        review = DetectorEvidenceReview(
            taxonomy=self.taxonomy,
            incident=incident,
            first_pass=first_pass,
            windows=windows,
            episodes=[],
            artifact_source=artifact_source,
            detector_conditions=self.rubric.conditions,
        )
        provider = self.provider
        runner = provider.runner or run_restricted_session
        session = runner(
            harness=provider.harness,
            prompt=agentic_detector_prompt(self.rubric, review=first_pass is not None),
            system_prompt=AGENTIC_DETECTOR_INSTRUCTIONS,
            review=review,
            mode=mode,
            model=provider.model,
            cli_path=provider.cli_path,
            effort=provider.effort,
            thinking=provider.thinking,
            thinking_budget_tokens=provider.thinking_budget_tokens,
            endpoint=provider.endpoint,
            max_turns=provider.max_turns,
        )
        submission = review.submission
        if submission is None:
            raise RuntimeError("agentic detection ended without a submission")
        usage = {
            key: value
            for key, value in (session.get("usage") or {}).items()
            if isinstance(value, int)
        }
        receipt = {
            **submission,
            "harness": provider.harness,
            "model": provider.model,
            "max_turns": provider.max_turns,
            "configured_max_turns": provider.max_turns,
            "tool_call_limit": provider.max_turns,
            "evidence_tool_calls": review.evidence_tool_calls,
            "total_tool_calls": review.total_tool_calls,
            "budget_exhausted": review.budget_exhausted,
            "tool_budget_semantics": AGENTIC_TOOL_BUDGET_SEMANTICS,
            "session": session,
            "tool_calls": review.tool_calls,
            "artifact_pins": list(review.artifact_pins.values()),
            "trace_reads": review.trace_reads,
            "resource_reads": review.resource_reads,
            "artifact_accesses": review.artifact_accesses,
            "artifact_reads": review.artifact_reads,
        }
        return submission, usage, receipt
