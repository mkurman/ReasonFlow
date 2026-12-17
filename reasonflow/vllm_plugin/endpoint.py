"""vLLM EndpointPlugin exposing ReasonFlow generation routes on `vllm serve`.

Registered under `[project.entry-points."vllm.endpoint_plugins"]`:

    # Dedicated ReasonFlow routes (/v1/reasonflow/completions, /v1/reasonflow/chat/completions):
    VLLM_PLUGINS=reasonflow vllm serve <model> --enable-prefix-caching

    # Also override native /v1/chat/completions and /v1/completions:
    reasonflow-serve <model> --replace-native --num-of-thinkers 4 --num-of-thoughts 3
    # or:
    VLLM_PLUGINS=reasonflow REASONFLOW_REPLACE_NATIVE=1 vllm serve <model> --enable-prefix-caching

When running inside `vllm serve`, chat completions delegate rendering, reasoning
parsing (`--reasoning-parser`), and tool-call parsing (`--enable-auto-tool-choice`
+ `--tool-call-parser`) directly to vLLM's `OpenAIServingChat` so streaming and
non-streaming responses match native vLLM protocol output field-for-field.
"""

from __future__ import annotations

import json
import time
import uuid
from argparse import Namespace
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Optional

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import State

from ..generation.config import ReasonFlowConfig
from .cli import ReasonFlowServerSettings, resolve_server_settings
from .engine import AsyncReasonFlowVLLM, ReasonFlowSamplingOptions, _normalize_logit_bias

_REASONFLOW_OVERRIDE_KEYS = frozenset(
    {
        "num_of_thinkers",
        "num_of_thoughts",
        "topk_thinkers",
        "acceptance_threshold",
        "temperatures",
        "diversity_weight",
        "dynamic_temperature",
        "min_temperature",
        "max_temperature",
        "uncertainty_threshold",
        "min_acceptance_threshold",
        "max_acceptance_threshold",
        "branch_on_fork",
        "branch_threshold",
    }
)


class _ReasonFlowParamsMixin(BaseModel):
    """OpenAI-compatible request fields + optional per-request ReasonFlow overrides."""

    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    temperature: Optional[float] = Field(default=None, ge=0.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    top_k: Optional[int] = None
    min_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    presence_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    repetition_penalty: Optional[float] = Field(default=None, gt=0.0)
    logit_bias: Optional[dict[str | int, float]] = None
    bad_words: Optional[list[str]] = None
    min_tokens: Optional[int] = Field(default=None, ge=0)
    ignore_eos: Optional[bool] = None
    stop: Optional[str | list[str]] = None
    stop_token_ids: Optional[list[int]] = None
    stream: bool = False
    seed: Optional[int] = None

    # Optional per-request ReasonFlow overrides (None -> inherit server CLI/env defaults)
    num_of_thinkers: Optional[int] = Field(default=None, ge=1)
    num_of_thoughts: Optional[int] = Field(default=None, ge=1)
    topk_thinkers: Optional[int] = Field(default=None, ge=1)
    acceptance_threshold: Optional[float] = Field(default=None, ge=0.0)
    temperatures: Optional[list[float]] = None
    diversity_weight: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    dynamic_temperature: Optional[bool] = None
    min_temperature: Optional[float] = Field(default=None, gt=0.0)
    max_temperature: Optional[float] = Field(default=None, gt=0.0)
    uncertainty_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_acceptance_threshold: Optional[float] = Field(default=None, ge=0.0)
    max_acceptance_threshold: Optional[float] = Field(default=None, ge=0.0)
    branch_on_fork: Optional[bool] = None
    branch_threshold: Optional[float] = Field(default=None, ge=0.0)

    def effective_max_tokens(self, default: int = 256) -> int:
        if self.max_completion_tokens is not None:
            return self.max_completion_tokens
        if self.max_tokens is not None:
            return self.max_tokens
        return default

    def effective_stop_strings(self) -> Optional[list[str]]:
        if self.stop is None:
            return None
        if isinstance(self.stop, str):
            return [self.stop] if self.stop else None
        return [s for s in self.stop if s] or None

    def to_sampling_options(
        self, defaults: Optional[dict[str, Any]] = None
    ) -> ReasonFlowSamplingOptions:
        d = defaults or {}
        return ReasonFlowSamplingOptions(
            temperature=(
                self.temperature
                if self.temperature is not None
                else float(d.get("temperature", 0.0))
            ),
            top_p=(
                self.top_p
                if self.top_p is not None
                else float(d.get("top_p", 1.0))
            ),
            top_k=(
                self.top_k
                if self.top_k is not None
                else int(d.get("top_k", -1))
            ),
            min_p=(
                self.min_p
                if self.min_p is not None
                else float(d.get("min_p", 0.0))
            ),
            presence_penalty=(
                self.presence_penalty
                if self.presence_penalty is not None
                else float(d.get("presence_penalty", 0.0))
            ),
            frequency_penalty=(
                self.frequency_penalty
                if self.frequency_penalty is not None
                else float(d.get("frequency_penalty", 0.0))
            ),
            repetition_penalty=(
                self.repetition_penalty
                if self.repetition_penalty is not None
                else float(d.get("repetition_penalty", 1.0))
            ),
            logit_bias=_normalize_logit_bias(self.logit_bias),
            bad_words=list(self.bad_words) if self.bad_words else None,
            min_tokens=(
                self.min_tokens
                if self.min_tokens is not None
                else int(d.get("min_tokens", 0))
            ),
            ignore_eos=(
                self.ignore_eos
                if self.ignore_eos is not None
                else bool(d.get("ignore_eos", False))
            ),
        )

    def to_reasonflow_config(self, base: ReasonFlowConfig) -> ReasonFlowConfig:
        overrides: dict[str, Any] = {}
        for field_name in (
            "num_of_thinkers",
            "num_of_thoughts",
            "topk_thinkers",
            "acceptance_threshold",
            "diversity_weight",
            "dynamic_temperature",
            "min_temperature",
            "max_temperature",
            "uncertainty_threshold",
            "min_acceptance_threshold",
            "max_acceptance_threshold",
        ):
            val = getattr(self, field_name)
            if val is not None:
                overrides[field_name] = val

        if self.temperatures is not None:
            if len(self.temperatures) != 2 or any(t <= 0 for t in self.temperatures):
                raise HTTPException(
                    status_code=400,
                    detail="`temperatures` must be a 2-element list of positive floats.",
                )
            overrides["temperatures"] = [
                float(self.temperatures[0]),
                float(self.temperatures[1]),
            ]
        else:
            overrides["temperatures"] = list(base.temperatures)

        return replace(base, **overrides)


class ReasonFlowCompletionRequest(_ReasonFlowParamsMixin):
    prompt: str | list[int] | list[str]


class ReasonFlowChatCompletionRequest(_ReasonFlowParamsMixin):
    messages: list[dict[str, Any]]


def _normalize_completion_prompt(prompt: str | list[int] | list[str]) -> str | list[int]:
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], str):
        return prompt[0]
    return prompt  # type: ignore[return-value]


def _normalize_chat_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten OpenAI multi-part text content lists into plain strings for fallback chat templates."""
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
                and part.get("type") in (None, "text", "input_text")
            ]
            msg = {**msg, "content": "".join(parts)}
        normalized.append(msg)
    return normalized


def _compute_accurate_reasoning_tokens(
    parser: Any,
    prompt_token_ids: Sequence[int],
    output_token_ids: Sequence[int],
    reasoning_text: Optional[str],
    tokenizer: Any,
    reported_count: Optional[int] = None,
) -> int:
    """Compute exact reasoning token count across all parsers and prompt modes.

    Fixes two known undercount cases in vLLM reasoning parsers:
      1. Prompt-opened reasoning (`--force-think` / `continue_final_message` where
         `<think>` is in `prompt_token_ids`, not `output_token_ids`):
         `BaseThinkingReasoningParser.count_reasoning_tokens` starts at depth 0
         and misses all tokens before `</think>`.
      2. Multi-token plain-text `<think>` markup where `start_token_id` is absent
         from `output_token_ids` even though `reasoning_text` was extracted.
    """
    total_out = len(output_token_ids)
    if total_out == 0:
        return 0

    rp = getattr(parser, "reasoning_parser", parser) if parser is not None else None
    start_id = getattr(rp, "start_token_id", None)
    end_id = getattr(rp, "end_token_id", None)

    span_count: Optional[int] = None
    if isinstance(start_id, int) and isinstance(end_id, int):
        # Check if prompt ended inside an open reasoning span (<think> after last </think>)
        initial_depth = 0
        tail = prompt_token_ids[-64:] if len(prompt_token_ids) > 64 else prompt_token_ids
        for tid in reversed(tail):
            if tid == start_id:
                initial_depth = 1
                break
            if tid == end_id:
                initial_depth = 0
                break

        # Also handle implicit open reasoning if </think> appears before any <think> in output
        if initial_depth == 0:
            for tid in output_token_ids:
                if tid == start_id:
                    break
                if tid == end_id:
                    initial_depth = 1
                    break

        in_reasoning = initial_depth > 0
        count = 0
        for tid in output_token_ids:
            if tid == start_id:
                in_reasoning = True
                continue
            if tid == end_id:
                in_reasoning = False
                continue
            if in_reasoning:
                count += 1
        span_count = count

    base_count = span_count if span_count is not None else int(reported_count or 0)

    if reasoning_text and reasoning_text.strip():
        text_tok_count = 0
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            try:
                text_tok_count = min(
                    total_out,
                    len(tokenizer.encode(reasoning_text, add_special_tokens=False)),
                )
            except TypeError:
                text_tok_count = min(total_out, len(tokenizer.encode(reasoning_text)))
            except Exception:
                text_tok_count = 0

        if text_tok_count > 0 and (
            base_count == 0 or base_count < max(1, text_tok_count // 2)
        ):
            return text_tok_count
        return min(total_out, base_count)

    return min(total_out, base_count)


async def _serve_chat_via_openai_serving(
    serving_chat: Any,
    body: ReasonFlowChatCompletionRequest,
    raw_request: Request,
    rf_config: ReasonFlowConfig,
    engine_client: Any,
    default_model_name: str,
    branch_on_fork: bool,
    branch_threshold: Optional[float],
):
    """Run ReasonFlow token generation through vLLM's native `OpenAIServingChat`.

    Preserves native chat templates (`tools`, `tool_choice`, `reasoning_effort`,
    `chat_template_kwargs`), reasoning parsers (`--reasoning-parser`), tool-call
    parsers (`--enable-auto-tool-choice --tool-call-parser`), and usage details.
    """
    from vllm.entrypoints.generate.base.protocol import RequestResponseMetadata
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse
    from vllm.entrypoints.serve.utils.api_utils import get_max_tokens
    from vllm.outputs import CompletionOutput, RequestOutput

    raw_payload = body.model_dump(exclude_none=True)
    for rf_key in _REASONFLOW_OVERRIDE_KEYS:
        raw_payload.pop(rf_key, None)
    if not raw_payload.get("model"):
        raw_payload["model"] = default_model_name

    try:
        chat_req = ChatCompletionRequest.model_validate(raw_payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tokenizer = serving_chat.renderer.tokenizer
    chat_template_kwargs = serving_chat._effective_chat_template_kwargs(chat_req)
    parser = (
        serving_chat._make_parser(chat_req, tokenizer, chat_template_kwargs)
        if serving_chat.parser_cls is not None
        else None
    )

    rendered = await serving_chat.render_chat_request(chat_req)
    if isinstance(rendered, ErrorResponse):
        return JSONResponse(
            content=rendered.model_dump(),
            status_code=rendered.error.code,
        )

    conversation, engine_inputs = rendered
    engine_input = engine_inputs[0]
    prompt_token_ids = list(
        serving_chat._extract_prompt_components(engine_input).token_ids
    )

    request_id = f"chatcmpl-rf-{uuid.uuid4().hex[:12]}"
    request_metadata = RequestResponseMetadata(request_id=request_id)
    raw_request.state.request_metadata = request_metadata

    lora_request = serving_chat._maybe_get_adapters(
        chat_req, supports_default_mm_loras=True
    )
    model_name = serving_chat.models.model_name(lora_request)

    requested_max_tokens = (
        chat_req.max_completion_tokens
        if chat_req.max_completion_tokens is not None
        else raw_payload.get("max_tokens")
    )
    max_tokens = get_max_tokens(
        serving_chat.model_config.max_model_len,
        requested_max_tokens,
        serving_chat._extract_prompt_len(engine_input),
        serving_chat.default_sampling_params,
        serving_chat.override_max_tokens,
        truncate_prompt_tokens=chat_req.truncate_prompt_tokens,
    )

    default_sp = serving_chat.default_sampling_params or {}
    sampling_opts = ReasonFlowSamplingOptions(
        temperature=(
            chat_req.temperature
            if chat_req.temperature is not None
            else float(default_sp.get("temperature", 0.0))
        ),
        top_p=(
            chat_req.top_p
            if chat_req.top_p is not None
            else float(default_sp.get("top_p", 1.0))
        ),
        top_k=(
            chat_req.top_k
            if chat_req.top_k is not None
            else int(default_sp.get("top_k", -1))
        ),
        min_p=(
            chat_req.min_p
            if chat_req.min_p is not None
            else float(default_sp.get("min_p", 0.0))
        ),
        presence_penalty=(
            chat_req.presence_penalty
            if chat_req.presence_penalty is not None
            else float(default_sp.get("presence_penalty", 0.0))
        ),
        frequency_penalty=(
            chat_req.frequency_penalty
            if chat_req.frequency_penalty is not None
            else float(default_sp.get("frequency_penalty", 0.0))
        ),
        repetition_penalty=(
            chat_req.repetition_penalty
            if chat_req.repetition_penalty is not None
            else float(default_sp.get("repetition_penalty", 1.0))
        ),
        logit_bias=_normalize_logit_bias(chat_req.logit_bias),
        bad_words=list(chat_req.bad_words) if getattr(chat_req, "bad_words", None) else None,
        min_tokens=(
            chat_req.min_tokens
            if getattr(chat_req, "min_tokens", None) is not None
            else int(default_sp.get("min_tokens", 0))
        ),
        ignore_eos=(
            bool(chat_req.ignore_eos)
            if getattr(chat_req, "ignore_eos", None) is not None
            else bool(default_sp.get("ignore_eos", False))
        ),
    )

    stop_strings: Optional[list[str]] = None
    if chat_req.stop is not None:
        stop_strings = (
            [chat_req.stop]
            if isinstance(chat_req.stop, str)
            else list(chat_req.stop)
        )

    # Preserve special tokens (e.g. <think>, </think>, <tool_call>, </tool_call>)
    # whenever a reasoning/tool parser is active so vLLM's parser sees exact tags.
    skip_special_tokens = (
        False
        if parser is not None
        else bool(
            chat_req.skip_special_tokens
            if chat_req.skip_special_tokens is not None
            else True
        )
    )

    runner = AsyncReasonFlowVLLM(
        config=rf_config,
        engine_client=engine_client,
        tokenizer=tokenizer,
        branch_on_fork=branch_on_fork,
        branch_threshold=branch_threshold,
    )

    if chat_req.stream:
        streamed_token_ids: list[int] = []

        async def _delta_result_generator():
            async for chunk in runner.generate_stream(
                prompt=prompt_token_ids,
                max_new_tokens=max_tokens,
                sampling=sampling_opts,
                stop_token_ids=chat_req.stop_token_ids,
                stop_strings=stop_strings,
                skip_special_tokens=skip_special_tokens,
                apply_chat_template=False,
                seed=chat_req.seed,
                request_id_prefix=request_id,
            ):
                streamed_token_ids.append(chunk.token_id)
                yield RequestOutput(
                    request_id=request_id,
                    prompt=None,
                    prompt_token_ids=prompt_token_ids,
                    prompt_logprobs=None,
                    outputs=[
                        CompletionOutput(
                            index=0,
                            text=chunk.delta_text,
                            token_ids=[chunk.token_id],
                            cumulative_logprob=None,
                            logprobs=None,
                            finish_reason=chunk.finish_reason,
                        )
                    ],
                    finished=chunk.finish_reason is not None,
                )

        async def _sse_with_accurate_usage():
            streamed_reasoning_parts: list[str] = []
            try:
                async for sse_chunk in serving_chat.chat_completion_stream_generator_raw(
                    chat_req,
                    _delta_result_generator(),
                    request_id,
                    model_name,
                    conversation,
                    tokenizer,
                    request_metadata,
                    chat_template_kwargs=chat_template_kwargs,
                ):
                    if isinstance(sse_chunk, ErrorResponse):
                        yield f"data: {sse_chunk.model_dump_json()}\n\n"
                        continue

                    if sse_chunk.choices:
                        delta = sse_chunk.choices[0].delta
                        if getattr(delta, "reasoning", None):
                            streamed_reasoning_parts.append(delta.reasoning)

                    if (
                        sse_chunk.usage is not None
                        and sse_chunk.usage.completion_tokens_details is not None
                    ):
                        reported = sse_chunk.usage.completion_tokens_details.reasoning_tokens
                        sse_chunk.usage.completion_tokens_details.reasoning_tokens = (
                            _compute_accurate_reasoning_tokens(
                                parser=parser,
                                prompt_token_ids=prompt_token_ids,
                                output_token_ids=streamed_token_ids,
                                reasoning_text="".join(streamed_reasoning_parts),
                                tokenizer=tokenizer,
                                reported_count=reported,
                            )
                        )

                    data = sse_chunk.model_dump_json(
                        exclude_unset=True, exclude_none=not sse_chunk.choices
                    )
                    yield f"data: {data}\n\n"
            except Exception as exc:
                data = serving_chat.create_streaming_error_response(exc)
                yield f"data: {data}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _sse_with_accurate_usage(),
            media_type="text/event-stream",
        )

    final_token_ids: list[int] = []

    async def _full_result_generator():
        res = await runner.generate_thoughts(
            prompt=prompt_token_ids,
            max_new_tokens=max_tokens,
            sampling=sampling_opts,
            stop_token_ids=chat_req.stop_token_ids,
            stop_strings=stop_strings,
            skip_special_tokens=skip_special_tokens,
            apply_chat_template=False,
            seed=chat_req.seed,
            request_id_prefix=request_id,
        )
        final_token_ids.extend(res.token_ids)
        yield RequestOutput(
            request_id=request_id,
            prompt=None,
            prompt_token_ids=prompt_token_ids,
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text=res.text,
                    token_ids=res.token_ids,
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason=res.finish_reason,
                )
            ],
            finished=True,
        )

    response = await serving_chat.chat_completion_full_generator(
        chat_req,
        _full_result_generator(),
        request_id,
        model_name,
        conversation,
        tokenizer,
        request_metadata,
        parser=parser,
    )
    if isinstance(response, ErrorResponse):
        return JSONResponse(
            content=response.model_dump(),
            status_code=response.error.code,
        )
    if (
        response.usage is not None
        and response.usage.completion_tokens_details is not None
        and response.choices
    ):
        reasoning_text = getattr(response.choices[0].message, "reasoning", None)
        reported = response.usage.completion_tokens_details.reasoning_tokens
        response.usage.completion_tokens_details.reasoning_tokens = (
            _compute_accurate_reasoning_tokens(
                parser=parser,
                prompt_token_ids=prompt_token_ids,
                output_token_ids=final_token_ids,
                reasoning_text=reasoning_text,
                tokenizer=tokenizer,
                reported_count=reported,
            )
        )
    return JSONResponse(content=response.model_dump())


class ReasonFlowEndpointPlugin:
    """`vllm.endpoint_plugins` plugin adding (and optionally replacing native) OpenAI routes."""

    name: str = "reasonflow"
    required_tasks: tuple[str, ...] | None = ("generate",)

    def attach_router(self, app: FastAPI) -> None:
        settings = resolve_server_settings(getattr(app.state, "args", None))
        app.state.reasonflow_settings = settings

        async def handle_completion(
            body: ReasonFlowCompletionRequest, request: Request
        ):
            engine_client = getattr(request.app.state, "reasonflow_engine_client", None)
            if engine_client is None:
                raise HTTPException(
                    status_code=503,
                    detail="ReasonFlow endpoint requires an active vLLM EngineClient.",
                )

            cur_settings: ReasonFlowServerSettings = getattr(
                request.app.state, "reasonflow_settings", settings
            )
            tokenizer = getattr(request.app.state, "reasonflow_tokenizer", None)
            model_name = body.model or getattr(
                request.app.state, "reasonflow_model_name", "reasonflow"
            )
            branch_on_fork = (
                body.branch_on_fork
                if body.branch_on_fork is not None
                else cur_settings.branch_on_fork
            )
            branch_threshold = (
                body.branch_threshold
                if body.branch_threshold is not None
                else cur_settings.branch_threshold
            )
            runner = AsyncReasonFlowVLLM(
                config=body.to_reasonflow_config(cur_settings.default_config),
                engine_client=engine_client,
                tokenizer=tokenizer,
                branch_on_fork=branch_on_fork,
                branch_threshold=branch_threshold,
            )
            prompt = _normalize_completion_prompt(body.prompt)
            max_tokens = body.effective_max_tokens()
            sampling_opts = body.to_sampling_options()
            stop_strings = body.effective_stop_strings()
            req_id = f"cmpl-rf-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if body.stream:
                async def event_stream():
                    async for chunk in runner.generate_stream(
                        prompt=prompt,
                        max_new_tokens=max_tokens,
                        sampling=sampling_opts,
                        stop_token_ids=body.stop_token_ids,
                        stop_strings=stop_strings,
                        apply_chat_template=False,
                        seed=body.seed,
                        request_id_prefix=req_id,
                    ):
                        payload = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": chunk.delta_text,
                                    "finish_reason": chunk.finish_reason,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"
                    yield "data: [DONE]\n\n"

                return StreamingResponse(event_stream(), media_type="text/event-stream")

            result = await runner.generate_thoughts(
                prompt=prompt,
                max_new_tokens=max_tokens,
                sampling=sampling_opts,
                stop_token_ids=body.stop_token_ids,
                stop_strings=stop_strings,
                apply_chat_template=False,
                seed=body.seed,
                request_id_prefix=req_id,
            )
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "text": result.text,
                            "finish_reason": result.finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.prompt_tokens + result.completion_tokens,
                    },
                    "reasonflow": {
                        "best_thinkers_summary": result.best_thinkers_summary,
                    },
                }
            )

        async def handle_chat_completion(
            body: ReasonFlowChatCompletionRequest, request: Request
        ):
            engine_client = getattr(request.app.state, "reasonflow_engine_client", None)
            if engine_client is None:
                raise HTTPException(
                    status_code=503,
                    detail="ReasonFlow endpoint requires an active vLLM EngineClient.",
                )

            cur_settings: ReasonFlowServerSettings = getattr(
                request.app.state, "reasonflow_settings", settings
            )
            rf_config = body.to_reasonflow_config(cur_settings.default_config)
            model_name = body.model or getattr(
                request.app.state, "reasonflow_model_name", "reasonflow"
            )

            branch_on_fork = (
                body.branch_on_fork
                if body.branch_on_fork is not None
                else cur_settings.branch_on_fork
            )
            branch_threshold = (
                body.branch_threshold
                if body.branch_threshold is not None
                else cur_settings.branch_threshold
            )

            # Delegate through vLLM's native OpenAIServingChat when available so
            # --reasoning-parser, --tool-call-parser, --enable-auto-tool-choice,
            # and chat template tool rendering work identically to native vLLM.
            serving_chat = getattr(request.app.state, "openai_serving_chat", None)
            if serving_chat is not None:
                return await _serve_chat_via_openai_serving(
                    serving_chat=serving_chat,
                    body=body,
                    raw_request=request,
                    rf_config=rf_config,
                    engine_client=engine_client,
                    default_model_name=model_name,
                    branch_on_fork=branch_on_fork,
                    branch_threshold=branch_threshold,
                )

            # Standalone fallback when OpenAIServingChat is not attached (e.g. unit tests)
            tokenizer = getattr(request.app.state, "reasonflow_tokenizer", None)
            runner = AsyncReasonFlowVLLM(
                config=rf_config,
                engine_client=engine_client,
                tokenizer=tokenizer,
                branch_on_fork=branch_on_fork,
                branch_threshold=branch_threshold,
            )
            messages = _normalize_chat_messages(body.messages)
            max_tokens = body.effective_max_tokens()
            sampling_opts = body.to_sampling_options()
            stop_strings = body.effective_stop_strings()
            req_id = f"chatcmpl-rf-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if body.stream:
                async def event_stream():
                    first = True
                    async for chunk in runner.generate_stream(
                        prompt=messages,
                        max_new_tokens=max_tokens,
                        sampling=sampling_opts,
                        stop_token_ids=body.stop_token_ids,
                        stop_strings=stop_strings,
                        apply_chat_template=True,
                        seed=body.seed,
                        request_id_prefix=req_id,
                    ):
                        delta: dict[str, Any] = {"content": chunk.delta_text}
                        if first:
                            delta["role"] = "assistant"
                            first = False
                        payload = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": chunk.finish_reason,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"
                    yield "data: [DONE]\n\n"

                return StreamingResponse(event_stream(), media_type="text/event-stream")

            result = await runner.generate_thoughts(
                prompt=messages,
                max_new_tokens=max_tokens,
                sampling=sampling_opts,
                stop_token_ids=body.stop_token_ids,
                stop_strings=stop_strings,
                apply_chat_template=True,
                seed=body.seed,
                request_id_prefix=req_id,
            )
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": result.text,
                            },
                            "finish_reason": result.finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.prompt_tokens + result.completion_tokens,
                    },
                    "reasonflow": {
                        "best_thinkers_summary": result.best_thinkers_summary,
                    },
                }
            )

        rf_router = APIRouter(prefix="/v1/reasonflow", tags=["reasonflow"])
        rf_router.add_api_route("/completions", handle_completion, methods=["POST"])
        rf_router.add_api_route(
            "/chat/completions", handle_chat_completion, methods=["POST"]
        )
        app.include_router(rf_router)

        if settings.replace_native:
            native_router = APIRouter(prefix="/v1", tags=["reasonflow-native"])
            native_router.add_api_route(
                "/completions", handle_completion, methods=["POST"]
            )
            native_router.add_api_route(
                "/chat/completions", handle_chat_completion, methods=["POST"]
            )
            app.include_router(native_router)

    async def init_state(
        self,
        engine_client: Any,
        state: State,
        args: Namespace,
    ) -> None:
        state.reasonflow_settings = resolve_server_settings(args)
        state.reasonflow_engine_client = engine_client
        state.reasonflow_tokenizer = (
            engine_client.renderer.get_tokenizer()
            if engine_client is not None
            and getattr(engine_client, "renderer", None) is not None
            else None
        )
        model_name = getattr(args, "served_model_name", None) or getattr(
            args, "model", None
        )
        if isinstance(model_name, list) and model_name:
            model_name = model_name[0]
        state.reasonflow_model_name = model_name or "reasonflow"
