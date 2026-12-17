# ReasonFlow 🧠

ReasonFlow implements multi-path speculative reasoning for large language models.  
At uncertain decision points, it branches multiple parallel **thinkers**, rolls out short speculative lookahead **thoughts** in raw logit space, scores paths by likelihood and diversity, and fuses the best thinkers before committing the next token.

It works in two modes:
1. **HuggingFace Transformers (`ReasonFlow`)** — drop-in wrapper over `PreTrainedModel` with `DynamicCache` cropping, sliced `lm_head` projection, and preallocated decode buffers.
2. **vLLM Plugin (`reasonflow.vllm_plugin`)** — native vLLM V2 `LogitsProcessor` + `EndpointPlugin` + `reasonflow-serve` CLI backed by Automatic Prefix Caching (APC), Adaptive Branch-on-Fork, GPU-native cross-fork penalties, and full vLLM reasoning & tool-call parser integration.

![ReasonFlow by mkurman; Grok 3 image](/assets/reasonflow.jpg)

---

## Core Concepts

- **`num_of_thinkers`**: Number of parallel reasoning paths explored at each fork.
- **`num_of_thoughts`**: Number of speculative lookahead tokens rolled out per thinker before scoring and discarding unaccepted branches.
- **`topk_thinkers`**: Number of top-scoring thinkers fused to pick the committed token.
- **`acceptance_threshold` & `temperatures`**: Controls step-0 rank-$r$ top-k swapping vs. logit-space temperature shifting ($\log t_0, \log t_1$).
- **`diversity_weight`**: Balances path likelihood against inter-thinker diversity (last-layer hidden-state cosine diversity in HF; rollout distribution diversity in vLLM).
- **`dynamic_temperature`**: Adapts exploration temperatures across generation progress and confidence.

---

## Installation

### HuggingFace Only
```bash
git clone https://github.com/mkurman/ReasonFlow.git
cd ReasonFlow
pip install -e .
```

### With vLLM Plugin
Install into an environment that has vLLM (0.8+ / vLLM V2 model runner such as 0.33+):

```bash
pip install -e ".[vllm]"
```

If you already have a working vLLM virtualenv and want to avoid modifying existing `torch` / `transformers` / `vllm` versions:

```bash
uv pip install --python /path/to/venv/bin/python --no-deps --no-build-isolation -e .
# or:
/path/to/venv/bin/python -m pip install --no-deps --no-build-isolation -e .
```

Installing the package automatically registers three entry points:
- `vllm.logits_processors` → `reasonflow.vllm_plugin.logits_processor:ReasonFlowLogitsProcessor`
- `vllm.endpoint_plugins` → `reasonflow.vllm_plugin.endpoint:ReasonFlowEndpointPlugin`
- CLI script → `reasonflow-serve`

---

## Using the vLLM Plugin

### 1. Online Serving with `reasonflow-serve` (Recommended)

`reasonflow-serve` accepts **all standard `vllm serve` flags** plus ReasonFlow CLI flags, automatically enables `VLLM_PLUGINS=reasonflow`, and propagates settings to worker processes.

Pass `--replace-native` to route standard `/v1/chat/completions` and `/v1/completions` traffic through ReasonFlow (so any OpenAI SDK / client works with zero URL changes):

```bash
reasonflow-serve /path/to/model \
  --replace-native \
  --num-of-thinkers 4 \
  --num-of-thoughts 3 \
  --topk-thinkers 2 \
  --acceptance-threshold 0.5 \
  --diversity-weight 0.3 \
  --enable-prefix-caching \
  --dtype bfloat16 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --host 0.0.0.0 \
  --port 8000
```

Inspect all ReasonFlow CLI flags anytime via:
```bash
reasonflow-serve --help=ReasonFlow
```

### 2. Online Serving with Plain `vllm serve`

You can also use stock `vllm serve` directly by allowlisting `reasonflow` in `VLLM_PLUGINS` (combinable with other plugins, e.g. `VLLM_PLUGINS=braincell_v2,reasonflow`) and configuring defaults via `REASONFLOW_*` environment variables:

```bash
VLLM_PLUGINS=reasonflow \
REASONFLOW_REPLACE_NATIVE=1 \
REASONFLOW_NUM_OF_THINKERS=4 \
REASONFLOW_NUM_OF_THOUGHTS=3 \
REASONFLOW_TOPK_THINKERS=2 \
vllm serve /path/to/model \
  --dtype bfloat16 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --host 0.0.0.0 \
  --port 8000
```

> **Tip:** Always pass `--enable-prefix-caching` so all `N` thinkers share prefix KV blocks in $O(1)$ VRAM without recomputing the shared prefix on forks.

### 3. Calling the API Endpoints

- **Dedicated routes (always mounted):**
  - `POST /v1/reasonflow/chat/completions`
  - `POST /v1/reasonflow/completions`
- **Native OpenAI routes (overridden when `--replace-native` or `REASONFLOW_REPLACE_NATIVE=1` is set):**
  - `POST /v1/chat/completions`
  - `POST /v1/completions`

Standard OpenAI requests inherit the server's CLI/env ReasonFlow defaults automatically, and can override any ReasonFlow parameter per request:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "your-model",
    "messages": [{"role": "user", "content": "Solve step by step: what is 17 * 23?"}],
    "temperature": 0.6,
    "top_p": 0.95,
    "presence_penalty": 1.2,
    "max_completion_tokens": 1024,
    "stream": true,
    "stream_options": {"include_usage": true},
    "num_of_thinkers": 4,
    "num_of_thoughts": 3,
    "topk_thinkers": 2
  }'
```

**Supported OpenAI / vLLM features in the endpoint plugin:**
- **Reasoning & tool-call parsers:** Delegates `/v1/chat/completions` through vLLM's `OpenAIServingChat`, so `--reasoning-parser` (e.g. `qwen3`, custom plugins), `--enable-auto-tool-choice`, `--tool-call-parser` (e.g. `hermes`), `tools`, `tool_choice`, `reasoning_effort`, `continue_final_message`, and `completion_tokens_details.reasoning_tokens` all work in both JSON and SSE streaming modes.
- **Full sampling parameter support:** `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias`, `bad_words`, `min_tokens`, `ignore_eos`, `stop`, `stop_token_ids`, and `seed`. Cross-fork `presence_penalty` and `frequency_penalty` execute directly on GPU inside `ReasonFlowLogitsProcessor` with no 1,024-token `logit_bias` cap and no double-counting.

### 4. Offline & Async Python Usage (`vllm.LLM` / `EngineClient`)

**Offline synchronous (`vllm.LLM`):**
```python
from reasonflow import ReasonFlowConfig
from reasonflow.vllm_plugin import ReasonFlowVLLM

rf = ReasonFlowVLLM(
    ReasonFlowConfig(
        num_of_thinkers=4,
        num_of_thoughts=3,
        topk_thinkers=2,
        diversity_weight=0.3,
    ),
    model="/path/to/model",
    dtype="bfloat16",
    enable_prefix_caching=True,
)

result = rf.generate_thoughts(
    "Explain the z-component of spin angular momentum.",
    max_new_tokens=256,
    temperature=0.6,
    top_p=0.95,
    presence_penalty=1.2,
)
print(result.text)
```

**Async streaming (`AsyncLLM` / `EngineClient`):**
```python
from reasonflow import ReasonFlowConfig
from reasonflow.vllm_plugin import AsyncReasonFlowVLLM

runner = AsyncReasonFlowVLLM(
    config=ReasonFlowConfig(num_of_thinkers=4, num_of_thoughts=3, topk_thinkers=2),
    engine_client=engine_client,
    branch_on_fork=True,       # Default: single fast stream on confident tokens, fork on uncertainty
    branch_threshold=None,     # None = exact lossless min(acceptance_threshold, t0 / t1)
)

async for chunk in runner.generate_stream(
    "Explain spin angular momentum.",
    max_new_tokens=256,
    temperature=0.6,
    presence_penalty=1.2,
):
    print(chunk.delta_text, end="", flush=True)
```

### 5. Adaptive Branch-on-Fork (Performance Tuning)

By default (`--branch-on-fork` / `REASONFLOW_BRANCH_ON_FORK=1`), `AsyncReasonFlowVLLM` runs a single continuous GPU-sampled vLLM stream on high-confidence tokens where raw top-2 ratio $p_1 / p_0 \le \min(\text{acceptance\_threshold}, t_0 / t_1)$ (where no thinker can diverge), and only branches all `N` thinkers × `K` thoughts at genuine decision forks:
- **Faster / fewer forks:** raise `--branch-threshold 0.55` (or `REASONFLOW_BRANCH_THRESHOLD=0.55`).
- **Always branch every token:** pass `--no-branch-on-fork` (or `REASONFLOW_BRANCH_ON_FORK=0`).

### 6. vLLM CLI & Environment Variable Reference

| `reasonflow-serve` CLI Flag | `vllm serve` Env Var | Default | Description |
| --- | --- | --- | --- |
| `--replace-native` | `REASONFLOW_REPLACE_NATIVE` | `False` | Also mount ReasonFlow on native `/v1/chat/completions` & `/v1/completions` |
| `--num-of-thinkers` | `REASONFLOW_NUM_OF_THINKERS` | `3` | Default parallel thinkers per fork |
| `--num-of-thoughts` | `REASONFLOW_NUM_OF_THOUGHTS` | `3` | Default speculative lookahead steps per thinker |
| `--topk-thinkers` | `REASONFLOW_TOPK_THINKERS` | `1` | Default top thinkers fused per token |
| `--acceptance-threshold` | `REASONFLOW_ACCEPTANCE_THRESHOLD` | `0.5` | Top-k swap probability-ratio threshold |
| `--reasonflow-temperatures T0 T1` | `REASONFLOW_TEMPERATURES` | `0.7 1.3` | Logit-space multipliers (`0.7,1.3` in env) when swap is skipped |
| `--diversity-weight` | `REASONFLOW_DIVERSITY_WEIGHT` | `0.3` | Diversity weight in thinker selection `[0.0, 1.0]` |
| `--[no-]dynamic-temperature` | `REASONFLOW_DYNAMIC_TEMPERATURE` | `True` | Enable/disable dynamic temperature scheduling |
| `--[no-]branch-on-fork` | `REASONFLOW_BRANCH_ON_FORK` | `True` | Single-stream fast path on confident tokens; branch on forks |
| `--branch-threshold` | `REASONFLOW_BRANCH_THRESHOLD` | `auto` | Override fork ratio threshold (default: exact lossless `min(thr, t0/t1)`) |
| `--reasonflow-min-temperature` / `--reasonflow-max-temperature` | `REASONFLOW_MIN_TEMPERATURE` / `REASONFLOW_MAX_TEMPERATURE` | `0.5` / `1.5` | Dynamic temperature clamp bounds |
| `--reasonflow-uncertainty-threshold` | `REASONFLOW_UNCERTAINTY_THRESHOLD` | `0.7` | Uncertainty threshold for relaxing acceptance threshold |
| `--reasonflow-min-acceptance-threshold` / `--reasonflow-max-acceptance-threshold` | `REASONFLOW_MIN_ACCEPTANCE_THRESHOLD` / `REASONFLOW_MAX_ACCEPTANCE_THRESHOLD` | `0.3` / `0.8` | Adaptive acceptance threshold bounds |

*(All short flags also accept a `--reasonflow-` prefix, e.g. `--reasonflow-replace-native`, `--reasonflow-num-of-thinkers`.)*

---

## Using with HuggingFace Transformers

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from reasonflow import ReasonFlow, ReasonFlowConfig

model_id = "meta-llama/Llama-3.2-3B-Instruct"
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(model_id)

config = ReasonFlowConfig(
    num_of_thinkers=4,
    num_of_thoughts=3,
    topk_thinkers=2,
    acceptance_threshold=0.5,
    temperatures=[0.7, 1.3],
    diversity_weight=0.3,
    dynamic_temperature=True,
    uncertainty_threshold=0.7,
)

rf = ReasonFlow(config, model, tokenizer)
output, best_thinkers_summary = rf.generate_thoughts(
    [{"role": "user", "content": "What is the z-component of spin angular momentum?"}],
    max_new_tokens=256,
    device="cuda",
    torch_dtype="bfloat16",
    apply_chat_template=True,
    stream=True,
)
```

---

## Testing & Benchmarking

Run all unit tests (CPU-safe; skips live GPU vLLM engine spinup unless opted in):
```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

Run the full suite including live GPU vLLM engine E2E tests (inside a vLLM venv):
```bash
RUN_VLLM_GPU_E2E=1 /path/to/vllm-venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

Run the HuggingFace throughput & peak VRAM benchmark:
```bash
python3 tests/benchmark_reasonflow.py
```
