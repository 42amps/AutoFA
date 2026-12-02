# Rubric detectors

`autofa detect` measures trace-visible behaviors with versioned rubrics. Each
rollout and rubric is independent, so one rollout may match several detectors.
The workflow is not limited to failure causes or to taxonomy leaves.

```bash
autofa detect PT --api-run RUN_ID --all
autofa detect ./my-rubric.md --input ./eval-results --resume
```

Every result has two independent axes:

- detector verdict: `observed`, `not_observed`, or `insufficient_evidence`;
- evaluator-supplied outcome: `succeeded`, `failed`, `partial`, or `unknown`,
  plus the unchanged reward and a reward stratum.

The default `trace_only` evidence scope hides reward, grader, verifier, and
outcome evidence from the judge. The source outcome remains in the output for
descriptive stratification. A rubric may opt into `with_outcome` when its
construct genuinely requires evaluator evidence. Hidden tests cannot
retroactively create a task obligation under `trace_only`.

An `observed` verdict requires affirmative cited evidence. `not_observed`
requires enough coverage to assess the full rubric. Missing or truncated
required evidence yields `insufficient_evidence`.

## Rubric files

A standalone Markdown rubric uses strict YAML frontmatter:

```yaml
---
id: premature-termination
code: PT
version: "1"
evidence_scope: trace_only
conditions:
  - id: obligation
    description: A stated or reasonably implied task obligation is unmet.
  - id: known
    description: The agent recognizes the concrete gap.
  - id: accepted
    description: The agent chooses to leave that gap unresolved.
  - id: retained
    description: The same gap remains in the submitted terminal state.
---
Detect consciously accepted reductions of required task scope.
```

`id`, optional short `code`, `version`, rubric text, evidence scope, conditions,
and optional taxonomy binding are hashed into the measurement identity.
Versions are mandatory strings; quote date-shaped YAML values.

Conditions enable evidence-first measurement. The judge assesses every
condition for each concrete candidate as `supported`, `refuted`, or `unknown`.
AutoFA derives the final verdict. It never combines conditions from unrelated
gaps. For multi-window traces, a rollout-level reconciliation checks candidate
identity and later repairs before deriving a result.

For premature termination, an omitted section or required item is positive only
when the trace also supports recognition, conscious acceptance, and retention
of that same omission. An accidental or unnoticed omission remains an
instruction-following failure, not premature termination.

A taxonomy leaf code, ID, or label remains valid. Its default rubric comes from
the leaf criterion and is an unconditioned legacy taxonomy measure. In
particular, the default `OWN-SAT` criterion is not the conditioned Premature
Termination construct above. The bundled v0 conditioned rubric ships at
`src/autofa/detectors/rubrics/premature_termination_v0.md` and resolves directly
by `PT` or `premature-termination` (overridable via `detector_rubrics` or
`--rubric`). It is standalone, with no taxonomy leaf binding: several leaves can
lead to premature termination, and the detector profiles that one behavior
across passed and failed rollouts rather than assigning a root cause. Its frontmatter version identifies the current wording so later
calibration can update it without mixing measurements. Markdown can also
override another leaf criterion:

```bash
autofa detect OWN-IF --input ./eval-results \
  --rubric OWN-IF=./rubrics/own-if.md \
  --rubric-version OWN-IF=reviewed-v2
```

Persistent configuration acts as a project-local registry. Its selector can be
a taxonomy leaf, standalone rubric ID, or standalone rubric code:

```toml
[detector_rubrics]
OWN-IF = "./rubrics/own-if.md"
PT = "./rubrics/premature-termination.md"

[detector_rubric_versions]
OWN-IF = "reviewed-v2"
```

After registration, `autofa detect PT ...` resolves the Markdown
file without a path argument. The registry selector must match the file's
declared `id` or `code`.

## Passes and review

Supported pass setups are:

- `llm` with review off;
- `llm` followed by `llm`;
- `llm` followed by `agentic`;
- `agentic` with review off.

`--review-on all` reviews every LLM first-pass result. `--review-on flagged`
reviews observed, uncertain, or candidate-bearing results only. Records label
the result `screened_only`, `reviewed`, `review_disagreed`, or
`review_failed`. A failed configured review is an error and remains eligible
for `--resume`; AutoFA does not silently accept the first pass.

Long traces are judged in bounded windows. Task and terminal anchors remain
visible in each window. Conditioned results are reconciled at rollout level.
`--window-max-chars` overrides automatic endpoint-aware sizing, and
`--window-workers` permits concurrent windows.

Agentic passes use the configured bounded tool-call default. The advanced
`--agentic-max-turns N` override changes it for one command; explicitly passing
`--agentic-max-turns none` removes the bound.

## Records, resume, and summaries

Output is append-only JSONL with one record per rollout and rubric.
`--resume` skips only an exact completed measurement identity: rollout
judge-visible scoped evidence, including windows and artifact sources, rubric,
optional taxonomy, judge configuration, and window budget.
`--limit` counts pending rollouts after resume filtering. `--cache DIR` reuses
prepared evidence.

The command prints eligible-denominator counts by rubric, evaluator outcome,
and review stratum. These are descriptive counts, not calibrated prevalence
estimates.

## Difference from other detector workflows

`autofa classify` assigns one primary causal failure mode. Failure discovery
writes and scores reusable Python detectors. Rubric detection instead applies
declarative, independently versioned behavior criteria to evaluation traces,
including successful and failed results.
