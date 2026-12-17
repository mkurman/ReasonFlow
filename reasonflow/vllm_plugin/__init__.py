"""vLLM plugin for ReasonFlow multi-path generation."""

from .cli import (
    ReasonFlowServerSettings,
    add_reasonflow_cli_args,
    ensure_vllm_plugin_enabled,
    export_settings_to_env,
    make_reasonflow_serve_parser,
    resolve_server_settings,
)
from .endpoint import ReasonFlowEndpointPlugin
from .engine import (
    AsyncReasonFlowVLLM,
    ReasonFlowGenerationResult,
    ReasonFlowSamplingOptions,
    ReasonFlowStepChunk,
    ReasonFlowVLLM,
    ThinkerRollout,
    build_thinker_sampling_params,
    score_and_select_next_token,
)
from .logits_processor import (
    EXTRA_ARG_ACCEPTANCE_THRESHOLD,
    EXTRA_ARG_FREQUENCY_PENALTY,
    EXTRA_ARG_ORIG_PROMPT_LEN,
    EXTRA_ARG_PRESENCE_PENALTY,
    EXTRA_ARG_TEMPERATURES,
    EXTRA_ARG_THINKER_ID,
    ReasonFlowLogitsProcessor,
    apply_step0_perturbation_to_logits,
)

__all__ = [
    "AsyncReasonFlowVLLM",
    "EXTRA_ARG_ACCEPTANCE_THRESHOLD",
    "EXTRA_ARG_FREQUENCY_PENALTY",
    "EXTRA_ARG_ORIG_PROMPT_LEN",
    "EXTRA_ARG_PRESENCE_PENALTY",
    "EXTRA_ARG_TEMPERATURES",
    "EXTRA_ARG_THINKER_ID",
    "ReasonFlowEndpointPlugin",
    "ReasonFlowGenerationResult",
    "ReasonFlowLogitsProcessor",
    "ReasonFlowSamplingOptions",
    "ReasonFlowServerSettings",
    "ReasonFlowStepChunk",
    "ReasonFlowVLLM",
    "ThinkerRollout",
    "add_reasonflow_cli_args",
    "apply_step0_perturbation_to_logits",
    "build_thinker_sampling_params",
    "ensure_vllm_plugin_enabled",
    "export_settings_to_env",
    "make_reasonflow_serve_parser",
    "resolve_server_settings",
    "score_and_select_next_token",
]
