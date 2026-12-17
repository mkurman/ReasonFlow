"""CLI arguments, environment configuration, and `reasonflow-serve` entrypoint for vLLM.

Usage:
    reasonflow-serve /path/to/model \\
        --replace-native \\
        --num-of-thinkers 4 \\
        --num-of-thoughts 3 \\
        --topk-thinkers 2 \\
        --acceptance-threshold 0.5 \\
        --diversity-weight 0.3 \\
        --enable-prefix-caching \\
        --dtype bfloat16 --port 8000

All ReasonFlow flags also have `REASONFLOW_*` environment variable equivalents so
they work both with `reasonflow-serve` (including multi-worker API servers) and
with plain `VLLM_PLUGINS=reasonflow vllm serve ...`.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Optional, Sequence

from ..generation.config import ReasonFlowConfig

ENV_REPLACE_NATIVE = "REASONFLOW_REPLACE_NATIVE"
ENV_NUM_OF_THINKERS = "REASONFLOW_NUM_OF_THINKERS"
ENV_NUM_OF_THOUGHTS = "REASONFLOW_NUM_OF_THOUGHTS"
ENV_TOPK_THINKERS = "REASONFLOW_TOPK_THINKERS"
ENV_ACCEPTANCE_THRESHOLD = "REASONFLOW_ACCEPTANCE_THRESHOLD"
ENV_TEMPERATURES = "REASONFLOW_TEMPERATURES"
ENV_DIVERSITY_WEIGHT = "REASONFLOW_DIVERSITY_WEIGHT"
ENV_DYNAMIC_TEMPERATURE = "REASONFLOW_DYNAMIC_TEMPERATURE"
ENV_MIN_TEMPERATURE = "REASONFLOW_MIN_TEMPERATURE"
ENV_MAX_TEMPERATURE = "REASONFLOW_MAX_TEMPERATURE"
ENV_UNCERTAINTY_THRESHOLD = "REASONFLOW_UNCERTAINTY_THRESHOLD"
ENV_MIN_ACCEPTANCE_THRESHOLD = "REASONFLOW_MIN_ACCEPTANCE_THRESHOLD"
ENV_MAX_ACCEPTANCE_THRESHOLD = "REASONFLOW_MAX_ACCEPTANCE_THRESHOLD"
ENV_BRANCH_ON_FORK = "REASONFLOW_BRANCH_ON_FORK"
ENV_BRANCH_THRESHOLD = "REASONFLOW_BRANCH_THRESHOLD"

_DEFAULT_SERVER_THINKERS = 3
_DEFAULT_SERVER_THOUGHTS = 3


@dataclass
class ReasonFlowServerSettings:
    """Resolved server-level ReasonFlow settings for the vLLM endpoint plugin."""

    replace_native: bool
    default_config: ReasonFlowConfig
    branch_on_fork: bool = True
    branch_threshold: Optional[float] = None


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def _parse_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


def _parse_temperatures_env(name: str, default: list[float]) -> list[float]:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return list(default)
    parts = [p.strip() for p in raw.replace(" ", ",").split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(
            f"{name} must specify exactly two positive floats (e.g. '0.7,1.3'), got {raw!r}"
        )
    vals = [float(p) for p in parts]
    if any(v <= 0 for v in vals):
        raise ValueError(f"{name} values must be positive, got {vals!r}")
    return vals


def add_reasonflow_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach ReasonFlow CLI arguments to an argparse / FlexibleArgumentParser."""
    group = parser.add_argument_group(
        "ReasonFlow",
        "Multi-path ReasonFlow generation strategy options.",
    )
    group.add_argument(
        "--replace-native",
        "--reasonflow-replace-native",
        dest="reasonflow_replace_native",
        action="store_true",
        default=None,
        help="Override native /v1/chat/completions and /v1/completions routes "
        "with ReasonFlow (also via REASONFLOW_REPLACE_NATIVE=1).",
    )
    group.add_argument(
        "--num-of-thinkers",
        "--reasonflow-num-of-thinkers",
        dest="reasonflow_num_of_thinkers",
        type=int,
        default=None,
        help=f"Default number of parallel thinkers (default: {_DEFAULT_SERVER_THINKERS}).",
    )
    group.add_argument(
        "--num-of-thoughts",
        "--reasonflow-num-of-thoughts",
        dest="reasonflow_num_of_thoughts",
        type=int,
        default=None,
        help=f"Default speculative lookahead thought steps per token (default: {_DEFAULT_SERVER_THOUGHTS}).",
    )
    group.add_argument(
        "--topk-thinkers",
        "--reasonflow-topk-thinkers",
        dest="reasonflow_topk_thinkers",
        type=int,
        default=None,
        help="Default number of top thinkers fused per token (default: 1).",
    )
    group.add_argument(
        "--acceptance-threshold",
        "--reasonflow-acceptance-threshold",
        dest="reasonflow_acceptance_threshold",
        type=float,
        default=None,
        help="Default probability-ratio threshold for step-0 top-k swap (default: 0.5).",
    )
    group.add_argument(
        "--reasonflow-temperatures",
        dest="reasonflow_temperatures",
        type=float,
        nargs=2,
        metavar=("T_PRIMARY", "T_ALT"),
        default=None,
        help="Two positive multipliers [t0, t1] applied in logit space when swap "
        "threshold is not met (default: 0.7 1.3).",
    )
    group.add_argument(
        "--diversity-weight",
        "--reasonflow-diversity-weight",
        dest="reasonflow_diversity_weight",
        type=float,
        default=None,
        help="Weight of thinker diversity in selection score [0.0, 1.0] (default: 0.3).",
    )
    group.add_argument(
        "--dynamic-temperature",
        "--reasonflow-dynamic-temperature",
        dest="reasonflow_dynamic_temperature",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable dynamic temperature scheduling (default: enabled).",
    )
    group.add_argument(
        "--reasonflow-min-temperature",
        dest="reasonflow_min_temperature",
        type=float,
        default=None,
        help="Minimum dynamic temperature bound (default: 0.5).",
    )
    group.add_argument(
        "--reasonflow-max-temperature",
        dest="reasonflow_max_temperature",
        type=float,
        default=None,
        help="Maximum dynamic temperature bound (default: 1.5).",
    )
    group.add_argument(
        "--reasonflow-uncertainty-threshold",
        dest="reasonflow_uncertainty_threshold",
        type=float,
        default=None,
        help="Uncertainty threshold above which acceptance threshold relaxes (default: 0.7).",
    )
    group.add_argument(
        "--reasonflow-min-acceptance-threshold",
        dest="reasonflow_min_acceptance_threshold",
        type=float,
        default=None,
        help="Minimum adaptive acceptance threshold (default: 0.3).",
    )
    group.add_argument(
        "--reasonflow-max-acceptance-threshold",
        dest="reasonflow_max_acceptance_threshold",
        type=float,
        default=None,
        help="Maximum adaptive acceptance threshold (default: 0.8).",
    )
    group.add_argument(
        "--branch-on-fork",
        "--reasonflow-branch-on-fork",
        dest="reasonflow_branch_on_fork",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run a single continuous fast stream on high-confidence tokens and only "
        "branch N thinkers at decision forks where top-2 prob ratio exceeds the fork "
        "threshold (lossless speedup, default: enabled; also REASONFLOW_BRANCH_ON_FORK).",
    )
    group.add_argument(
        "--branch-threshold",
        "--reasonflow-branch-threshold",
        dest="reasonflow_branch_threshold",
        type=float,
        default=None,
        help="Override top-2 prob ratio threshold p_1/p_0 for triggering multi-thinker "
        "branching (default: auto = exact lossless min(acceptance_threshold, t0/t1); "
        "also REASONFLOW_BRANCH_THRESHOLD).",
    )
    return parser


def resolve_server_settings(
    args: Optional[argparse.Namespace] = None,
) -> ReasonFlowServerSettings:
    """Resolve settings with precedence: CLI `args` > `REASONFLOW_*` env > defaults."""

    def _arg(attr: str):
        return getattr(args, attr, None) if args is not None else None

    base = ReasonFlowConfig(
        num_of_thinkers=_DEFAULT_SERVER_THINKERS,
        num_of_thoughts=_DEFAULT_SERVER_THOUGHTS,
    )

    replace_native = _arg("reasonflow_replace_native")
    if replace_native is None:
        replace_native = _parse_bool_env(ENV_REPLACE_NATIVE, False)

    num_of_thinkers = _arg("reasonflow_num_of_thinkers")
    if num_of_thinkers is None:
        num_of_thinkers = _parse_int_env(ENV_NUM_OF_THINKERS, base.num_of_thinkers)

    num_of_thoughts = _arg("reasonflow_num_of_thoughts")
    if num_of_thoughts is None:
        num_of_thoughts = _parse_int_env(ENV_NUM_OF_THOUGHTS, base.num_of_thoughts)

    topk_thinkers = _arg("reasonflow_topk_thinkers")
    if topk_thinkers is None:
        topk_thinkers = _parse_int_env(ENV_TOPK_THINKERS, base.topk_thinkers)

    acceptance_threshold = _arg("reasonflow_acceptance_threshold")
    if acceptance_threshold is None:
        acceptance_threshold = _parse_float_env(
            ENV_ACCEPTANCE_THRESHOLD, base.acceptance_threshold
        )

    temperatures = _arg("reasonflow_temperatures")
    if temperatures is None:
        temperatures = _parse_temperatures_env(ENV_TEMPERATURES, list(base.temperatures))
    else:
        temperatures = [float(temperatures[0]), float(temperatures[1])]

    diversity_weight = _arg("reasonflow_diversity_weight")
    if diversity_weight is None:
        diversity_weight = _parse_float_env(ENV_DIVERSITY_WEIGHT, base.diversity_weight)

    dynamic_temperature = _arg("reasonflow_dynamic_temperature")
    if dynamic_temperature is None:
        dynamic_temperature = _parse_bool_env(
            ENV_DYNAMIC_TEMPERATURE, base.dynamic_temperature
        )

    min_temperature = _arg("reasonflow_min_temperature")
    if min_temperature is None:
        min_temperature = _parse_float_env(ENV_MIN_TEMPERATURE, base.min_temperature)

    max_temperature = _arg("reasonflow_max_temperature")
    if max_temperature is None:
        max_temperature = _parse_float_env(ENV_MAX_TEMPERATURE, base.max_temperature)

    uncertainty_threshold = _arg("reasonflow_uncertainty_threshold")
    if uncertainty_threshold is None:
        uncertainty_threshold = _parse_float_env(
            ENV_UNCERTAINTY_THRESHOLD, base.uncertainty_threshold
        )

    min_acceptance_threshold = _arg("reasonflow_min_acceptance_threshold")
    if min_acceptance_threshold is None:
        min_acceptance_threshold = _parse_float_env(
            ENV_MIN_ACCEPTANCE_THRESHOLD, base.min_acceptance_threshold
        )

    max_acceptance_threshold = _arg("reasonflow_max_acceptance_threshold")
    if max_acceptance_threshold is None:
        max_acceptance_threshold = _parse_float_env(
            ENV_MAX_ACCEPTANCE_THRESHOLD, base.max_acceptance_threshold
        )

    branch_on_fork = _arg("reasonflow_branch_on_fork")
    if branch_on_fork is None:
        branch_on_fork = _parse_bool_env(ENV_BRANCH_ON_FORK, True)

    branch_threshold = _arg("reasonflow_branch_threshold")
    if branch_threshold is None:
        raw_bt = os.environ.get(ENV_BRANCH_THRESHOLD)
        if raw_bt is not None and raw_bt.strip() != "":
            branch_threshold = float(raw_bt.strip())

    if num_of_thinkers < 1:
        raise ValueError(f"--num-of-thinkers must be >= 1, got {num_of_thinkers}")
    if num_of_thoughts < 1:
        raise ValueError(f"--num-of-thoughts must be >= 1, got {num_of_thoughts}")
    if topk_thinkers < 1:
        raise ValueError(f"--topk-thinkers must be >= 1, got {topk_thinkers}")
    if acceptance_threshold < 0:
        raise ValueError(
            f"--acceptance-threshold must be >= 0, got {acceptance_threshold}"
        )
    if len(temperatures) != 2 or any(t <= 0 for t in temperatures):
        raise ValueError(
            f"--reasonflow-temperatures must be two positive floats, got {temperatures}"
        )
    if not (0.0 <= diversity_weight <= 1.0):
        raise ValueError(
            f"--diversity-weight must be in [0.0, 1.0], got {diversity_weight}"
        )
    if branch_threshold is not None and branch_threshold < 0.0:
        raise ValueError(
            f"--branch-threshold must be >= 0, got {branch_threshold}"
        )

    return ReasonFlowServerSettings(
        replace_native=bool(replace_native),
        default_config=ReasonFlowConfig(
            num_of_thinkers=int(num_of_thinkers),
            num_of_thoughts=int(num_of_thoughts),
            topk_thinkers=int(topk_thinkers),
            acceptance_threshold=float(acceptance_threshold),
            temperatures=temperatures,
            diversity_weight=float(diversity_weight),
            min_temperature=float(min_temperature),
            max_temperature=float(max_temperature),
            dynamic_temperature=bool(dynamic_temperature),
            uncertainty_threshold=float(uncertainty_threshold),
            min_acceptance_threshold=float(min_acceptance_threshold),
            max_acceptance_threshold=float(max_acceptance_threshold),
        ),
        branch_on_fork=bool(branch_on_fork),
        branch_threshold=float(branch_threshold) if branch_threshold is not None else None,
    )


def export_settings_to_env(settings: ReasonFlowServerSettings) -> None:
    """Propagate resolved CLI settings into env vars for spawned API server workers."""
    cfg = settings.default_config
    os.environ[ENV_REPLACE_NATIVE] = "1" if settings.replace_native else "0"
    os.environ[ENV_NUM_OF_THINKERS] = str(cfg.num_of_thinkers)
    os.environ[ENV_NUM_OF_THOUGHTS] = str(cfg.num_of_thoughts)
    os.environ[ENV_TOPK_THINKERS] = str(cfg.topk_thinkers)
    os.environ[ENV_ACCEPTANCE_THRESHOLD] = str(cfg.acceptance_threshold)
    os.environ[ENV_TEMPERATURES] = f"{cfg.temperatures[0]},{cfg.temperatures[1]}"
    os.environ[ENV_DIVERSITY_WEIGHT] = str(cfg.diversity_weight)
    os.environ[ENV_DYNAMIC_TEMPERATURE] = "1" if cfg.dynamic_temperature else "0"
    os.environ[ENV_MIN_TEMPERATURE] = str(cfg.min_temperature)
    os.environ[ENV_MAX_TEMPERATURE] = str(cfg.max_temperature)
    os.environ[ENV_UNCERTAINTY_THRESHOLD] = str(cfg.uncertainty_threshold)
    os.environ[ENV_MIN_ACCEPTANCE_THRESHOLD] = str(cfg.min_acceptance_threshold)
    os.environ[ENV_MAX_ACCEPTANCE_THRESHOLD] = str(cfg.max_acceptance_threshold)
    os.environ[ENV_BRANCH_ON_FORK] = "1" if settings.branch_on_fork else "0"
    if settings.branch_threshold is not None:
        os.environ[ENV_BRANCH_THRESHOLD] = str(settings.branch_threshold)
    else:
        os.environ.pop(ENV_BRANCH_THRESHOLD, None)


def ensure_vllm_plugin_enabled(plugin_name: str = "reasonflow") -> None:
    """Ensure `plugin_name` is allowlisted in `VLLM_PLUGINS` for endpoint plugin discovery."""
    existing = os.environ.get("VLLM_PLUGINS")
    if existing is None or existing.strip() == "":
        os.environ["VLLM_PLUGINS"] = plugin_name
        return
    names = [p.strip() for p in existing.split(",") if p.strip()]
    if plugin_name not in names:
        names.append(plugin_name)
        os.environ["VLLM_PLUGINS"] = ",".join(names)


def make_reasonflow_serve_parser() -> argparse.ArgumentParser:
    """Build the full `reasonflow-serve` parser (all `vllm serve` flags + ReasonFlow flags)."""
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser(
        prog="reasonflow-serve",
        description="Launch vLLM OpenAI-compatible API server with ReasonFlow "
        "multi-path generation strategy.",
    )
    parser = make_arg_parser(parser)
    parser = add_reasonflow_cli_args(parser)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entrypoint for `reasonflow-serve`."""
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.entrypoints.common.cli_args import validate_parsed_serve_args
    from vllm.entrypoints.common.startup import cli_env_setup
    from vllm.logger import configure_logging_from_args

    cli_env_setup()

    parser = make_reasonflow_serve_parser()
    args = parser.parse_args(argv)
    args.subparser = "serve"

    # Resolve & validate ReasonFlow flags, then propagate into env so both
    # single-process and multi-process API servers receive identical settings.
    settings = resolve_server_settings(args)
    export_settings_to_env(settings)
    ensure_vllm_plugin_enabled("reasonflow")

    configure_logging_from_args(args)
    validate_parsed_serve_args(args)
    ServeSubcommand.cmd(args)
