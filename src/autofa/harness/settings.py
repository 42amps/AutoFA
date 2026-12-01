# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve discovery and judge settings for the selected execution harness."""

from __future__ import annotations

import re
import subprocess
from typing import Any

from autofa.defaults import default_value, harness_default
from autofa.llm.endpoints import NO_AUTH, LLMEndpoint, endpoint_for_config, validate_base_url
from autofa.llm.hub import API_KEY_ENV_FALLBACKS, resolve_api_key_env

HARNESS_NAMES = {"claude": "Claude Code", "codex": "Codex"}


def validate_codex_auth(value: Any) -> str:
    """Validate the Codex authentication mode."""
    if not isinstance(value, str) or value not in {"endpoint", "login"}:
        raise ValueError("codex_auth must be endpoint or login")
    return value


def harness_endpoint(cfg: Any, harness: str) -> LLMEndpoint | None:
    """Return the configured LLM endpoint for a harness, or None for account auth."""
    from autofa.defaults import setting_value

    if harness == "codex":
        auth = validate_codex_auth(setting_value(cfg, "codex_auth"))
        return None if auth == "login" else endpoint_for_config(cfg)
    return None


def endpoint_readiness_problem(endpoint: LLMEndpoint) -> str | None:
    """Return a nonsecret readiness problem for an LLM endpoint, or None when usable."""
    if not endpoint.base_url or not endpoint.base_url.strip():
        return "no Detector LLM endpoint is configured (set feature_base_url or hub_base_url)"
    try:
        validate_base_url(endpoint.base_url)
    except ValueError as exc:
        return str(exc)
    key_env = endpoint.api_key_env.strip()
    if key_env == NO_AUTH:
        return None
    if not key_env or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env):
        return "the Detector LLM endpoint key must name an environment variable, or be 'none'"
    if resolve_api_key_env(key_env) is None:
        aliases = API_KEY_ENV_FALLBACKS if key_env == "INFERENCE_HUB_API_KEY" else ()
        tried = " / ".join((key_env, *aliases))
        return f"environment variable {tried} is not set"
    return None


class HarnessNotFoundError(FileNotFoundError):
    """No authenticated harness is available for a new AutoFA configuration."""


def _authentication_status(binary: str, harness: str) -> str | None:
    """Return a setup problem, or None when the CLI reports authenticated credentials."""
    command = [binary, "login", "status"] if harness == "codex" else [binary, "auth", "status"]
    try:
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=5, check=False,
        )
    except subprocess.TimeoutExpired:
        return "authentication check timed out"
    except OSError:
        return "could not run authentication check"
    # Both status commands document exit 0 as authenticated and exit 1 as logged out.
    # Never display their raw output: it may include account or credential details.
    if result.returncode == 0:
        return None
    if result.returncode == 1:
        return "not signed in"
    return "could not verify authentication; update the CLI and check its login status"


def harness_auth_status(
    binary: str,
    harness: str,
    *,
    endpoint: LLMEndpoint | None = None,
) -> str | None:
    """Return a setup problem, or None when the harness has usable credentials."""
    if endpoint is not None:
        return endpoint_readiness_problem(endpoint)
    return _authentication_status(binary, harness)


def detect_default_harness(
    *, codex_cli: str | None = None, claude_cli: str | None = None,
    cfg: Any = None,
) -> str:
    """Prefer endpoint-backed Codex, then authenticated account-backed harnesses."""
    from autofa.harness.claude_cli import find_claude_cli
    from autofa.harness.model_catalog import _find_codex_cli

    try:
        codex_binary = _find_codex_cli(codex_cli)
    except FileNotFoundError:
        codex_problem = "not installed or executable not found"
    else:
        try:
            endpoint = harness_endpoint(cfg, "codex")
        except ValueError as exc:
            codex_problem = str(exc)
        else:
            codex_problem = harness_auth_status(codex_binary, "codex", endpoint=endpoint)
            if (
                codex_problem is not None
                and endpoint is not None
                and not endpoint.base_url.strip()
            ):
                # No endpoint is configured yet (public defaults without a site preset).
                # Accept an existing `codex login` session instead of blocking first launch.
                login_problem = _authentication_status(codex_binary, "codex")
                codex_problem = (
                    None if login_problem is None
                    else f"{login_problem}; no Detector LLM endpoint configured"
                )
        if codex_problem is None:
            return "codex"
    # The SDK dependency's binary also works if the user's Claude credentials
    # are configured. Its presence alone is not evidence of authentication.
    claude_binary = find_claude_cli(claude_cli, required=False)
    claude_problem = "not installed or executable not found"
    if claude_binary:
        claude_problem = harness_auth_status(
            claude_binary,
            "claude",
            endpoint=harness_endpoint(cfg, "claude"),
        )
        if claude_problem is None:
            return "claude"
    raise HarnessNotFoundError(
        "No usable harness found. AutoFA requires Codex CLI or Claude Code.\n"
        f"  Codex: {codex_problem}.\n"
        f"  Claude Code: {claude_problem}.\n"
        "Install a harness if needed:\n"
        "  Codex CLI: https://developers.openai.com/codex/cli/\n"
        "    The default endpoint mode uses the configured Detector LLM endpoint.\n"
        "    For codex_auth='login', run: codex login\n"
        "  Claude Code: https://code.claude.com/docs/en/quickstart\n"
        "    Then run: claude auth login\n"
        "Make sure codex or claude is executable on PATH, or set\n"
        "AUTOFA_CODEX_CLI=/path/to/codex or AUTOFA_CLAUDE_CLI=/path/to/claude.\n"
        "For the bundled Claude SDK, set ANTHROPIC_API_KEY in .env or the environment.\n"
        "Then restart autofa.\n"
        "No new configuration was saved."
    )


def judge_harness(cfg: Any) -> str:
    selected = getattr(cfg, "behavior_judge_harness", default_value("behavior_judge_harness"))
    return getattr(cfg, "harness", default_value("harness")) if selected == "auto" else selected


def harness_model(harness: str, model: str, *, judge: bool = False, cfg: Any = None) -> str:
    # Switching only the harness in an existing TOML file should also switch
    # its untouched shipped model. Explicit custom deployments remain intact.
    if harness not in HARNESS_NAMES:
        return model
    field = "behavior_judge_model" if judge else "model"
    for other in HARNESS_NAMES:
        if other != harness and model in {
            harness_default(other, field), harness_default(other, field, cfg),
        }:
            return harness_default(harness, field, cfg)
    return model


def harness_cli(cfg: Any, harness: str) -> str | None:
    field = f"{harness}_cli"
    return getattr(cfg, field, default_value(field)) or None


def behavior_judge_settings(cfg: Any) -> dict[str, Any]:
    harness = judge_harness(cfg)

    def configured(name):
        field = "behavior_judge_" + name
        return getattr(cfg, field, harness_default(harness, field, cfg))

    return {
        "harness": harness,
        "model": harness_model(harness, configured("model"), judge=True, cfg=cfg),
        "cli_path": harness_cli(cfg, harness),
        "endpoint": harness_endpoint(cfg, harness),
        "effort": configured("effort"),
        "thinking": (harness_default(harness, "behavior_judge_thinking", cfg)
                     if harness == "codex" else configured("thinking")),
        "thinking_budget_tokens": configured("thinking_budget_tokens"),
    }


def validate_codex_effort(effort: str) -> None:
    # Codex advertises extensible strings, including levels beyond Claude's
    # SDK enum. The model picker supplies its actual supported choices.
    if not isinstance(effort, str) or not effort.strip() or len(effort) > 64:
        raise ValueError("effort must be default or a nonblank Codex reasoning effort")


def validate_harness_settings(cfg: Any) -> None:
    from autofa.defaults import setting_value
    from autofa.harness.thinking import reasoning_options

    validate_codex_auth(setting_value(cfg, "codex_auth"))
    if not isinstance(cfg.harness, str) or cfg.harness not in HARNESS_NAMES:
        raise ValueError("harness must be claude or codex")
    if (not isinstance(cfg.behavior_judge_harness, str)
            or cfg.behavior_judge_harness not in {"auto", *HARNESS_NAMES}):
        raise ValueError("behavior_judge_harness must be auto, claude or codex")
    for prefix, harness in (("", cfg.harness), ("behavior_judge_", judge_harness(cfg))):
        try:
            if harness == "codex":
                validate_codex_effort(getattr(cfg, prefix + "effort"))
            else:
                reasoning_options(
                    thinking=getattr(cfg, prefix + "thinking"),
                    effort=getattr(cfg, prefix + "effort"),
                    thinking_budget_tokens=getattr(cfg, prefix + "thinking_budget_tokens"),
                )
        except ValueError as exc:
            raise ValueError(prefix + str(exc)) from exc
