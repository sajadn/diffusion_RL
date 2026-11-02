# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compare frozen LLaDA two-stream merges with exact leftmost reveal scoring.

Source pass (batch=2): bidirectional fixed prompt, causal clean completion,
reverse-causal masked completion. Prompt queries cannot see the completion.
Query pass (batch=1, completion only): read cached source K/V at each layer,
with original RoPE positions. Target i sees prompt + clean j<i + masks j>=i.
The three mergers differ only in attention normalization, before attn_out.
This approximates the original denoiser; it is not an exact policy estimator.
"""

import argparse
import copy
import hashlib
import json
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import MethodType
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

METHODS = ("joint_softmax", "equal_weight", "count_weight")


@contextmanager
def replace_attention(model: Any, factory: Any) -> Iterator[None]:
    """Temporarily replace attention without changing model parameters."""
    blocks = model.model.transformer.blocks
    originals = [block.attention for block in blocks]
    try:
        for index, (block, original) in enumerate(zip(blocks, originals)):
            block.attention = MethodType(factory(index, original), block)
        yield
    finally:
        for block, original in zip(blocks, originals):
            block.attention = original


@contextmanager
def select_logits(model: Any, positions: slice) -> Iterator[None]:
    """Avoid projecting unused positions into the 126K-token vocabulary."""
    assert not model.config.weight_tying
    handle = model.model.transformer.ff_out.register_forward_pre_hook(
        lambda module, args: (args[0][:, positions],)
    )
    try:
        yield
    finally:
        handle.remove()


def source_pass(model: Any, prefix: torch.Tensor, clean: torch.Tensor) -> list:
    """Build per-layer K/V banks with no future clean-token paths."""
    p, b = prefix.numel(), clean.numel()
    s = p + b
    masked = torch.full_like(clean, model.config.mask_token_id)
    ids = torch.stack((torch.cat((prefix, clean)), torch.cat((prefix, masked))))
    allowed = torch.zeros((2, 1, s, s), dtype=torch.bool, device=ids.device)
    allowed[:, :, :, :p] = True
    allowed[0, 0, p:, p:] = torch.ones((b, b), device=ids.device).tril().bool()
    allowed[1, 0, p:, p:] = torch.ones((b, b), device=ids.device).triu().bool()
    bias = torch.zeros_like(allowed, dtype=torch.float32).masked_fill(
        ~allowed, -torch.inf
    )
    bank = [None] * model.config.n_layers

    def factory(index: int, original: Any) -> Any:
        def attention(
            block: Any,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attention_bias: Any = None,
            layer_past: Any = None,
            use_cache: bool = False,
        ) -> tuple:
            assert layer_past is None and not use_cache
            assert block.q_norm is None and block.k_norm is None
            bank[index] = (k, v)
            return original(q, k, v, attention_bias, layer_past, use_cache)

        return attention

    with replace_attention(model, factory):
        model.model(ids, attention_bias=bias, last_logits_only=True, use_cache=False)
    assert all(entry is not None for entry in bank)
    return bank


def query_pass(
    model: Any, bank: list, *, prefix_length: int, block_size: int, method: str
) -> torch.Tensor:
    """Merge prefix/suffix attention at every layer; queries never provide K/V."""
    assert method in METHODS
    p, b = prefix_length, block_size
    s = p + b
    device = bank[0][0].device
    i = torch.arange(b, device=device)[:, None]
    j = torch.arange(s, device=device)[None, :]
    left_allowed = (j < p + i)[None, None]
    right_allowed = (torch.arange(b, device=device)[None, :] >= i)[None, None]
    joint_allowed = torch.cat((left_allowed, right_allowed), dim=-1)

    def factory(index: int, original: Any) -> Any:
        def attention(
            block: Any,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attention_bias: Any = None,
            layer_past: Any = None,
            use_cache: bool = False,
        ) -> tuple:
            assert layer_past is None and not use_cache and attention_bias is None
            h = block.config.n_heads
            d = block.config.d_model // h
            assert block.config.effective_n_kv_heads == h
            saved_k, saved_v = bank[index]
            q = q.view(1, b, h, d).transpose(1, 2)
            keys = saved_k.view(2, s, h, d).transpose(1, 2)
            values = saved_v.view(2, s, h, d).transpose(1, 2)
            # Native RoPE puts b queries at positions s-b:s, as required.
            q, keys = block.rotary_emb(q, keys)
            left_k, right_k = keys[0:1], keys[1:2, :, p:]
            left_v, right_v = values[0:1], values[1:2, :, p:]
            if method == "joint_softmax":
                att = F.scaled_dot_product_attention(
                    q,
                    torch.cat((left_k, right_k), dim=-2),
                    torch.cat((left_v, right_v), dim=-2),
                    attn_mask=joint_allowed,
                )
            else:
                left = F.scaled_dot_product_attention(
                    q, left_k, left_v, attn_mask=left_allowed
                )
                right = F.scaled_dot_product_attention(
                    q, right_k, right_v, attn_mask=right_allowed
                )
                weight = (
                    0.5
                    if method == "equal_weight"
                    else ((p + torch.arange(b, device=device)).float() / s)[
                        None, None, :, None
                    ]
                )
                # Count weights accumulate in FP32; restore the model dtype.
                att = (weight * left + (1 - weight) * right).to(q.dtype)
            att = att.transpose(1, 2).contiguous().view(1, b, h * d)
            return block.attn_out(att), None

        return attention

    ids = torch.full(
        (1, b), model.config.mask_token_id, device=device, dtype=torch.long
    )
    with replace_attention(model, factory):
        return model(ids, use_cache=False).logits[0].float()


def exact_passes(model: Any, prefix: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """One native bidirectional forward per reveal state, with only target logits."""
    p, b = prefix.numel(), clean.numel()
    ids = torch.cat((prefix, torch.full_like(clean, model.config.mask_token_id)))[None]
    logits = []
    for i in range(b):
        with select_logits(model, slice(p + i, p + i + 1)):
            logits.append(model(ids, use_cache=False).logits[0, 0].float())
        ids[0, p + i] = clean[i]
    return torch.stack(logits)


def timed(call: Any) -> tuple:
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


@torch.inference_mode()
def self_test(model_path: str) -> dict:
    """Check exact one-layer parity and multi-layer noninterference on tiny models."""
    cfg = AutoConfig.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    for key, value in dict(
        d_model=32,
        n_heads=4,
        n_kv_heads=4,
        n_layers=1,
        mlp_hidden_size=64,
        embedding_size=128,
        vocab_size=128,
        max_sequence_length=64,
        mask_token_id=127,
        flash_attention=False,
    ).items():
        setattr(cfg, key, value)
    torch.manual_seed(17)
    prefix = torch.tensor([3, 5, 7])
    clean = torch.tensor([11, 13, 17, 19])
    model = AutoModel.from_config(cfg, trust_remote_code=True, init_params=True).eval()
    exact = exact_passes(model, prefix, clean)
    bank = source_pass(model, prefix, clean)
    approx = query_pass(
        model, bank, prefix_length=3, block_size=4, method="joint_softmax"
    )
    torch.testing.assert_close(approx, exact, atol=2e-6, rtol=2e-5)
    error = (approx - exact).abs().max().item()
    cfg = copy.deepcopy(cfg)
    cfg.n_layers = 3
    model = AutoModel.from_config(cfg, trust_remote_code=True, init_params=True).eval()
    bank = source_pass(model, prefix, clean)
    base = {
        m: query_pass(model, bank, prefix_length=3, block_size=4, method=m)
        for m in METHODS
    }
    max_leak = 0.0
    for i in range(4):
        changed = clean.clone()
        changed[i:] += 23
        altered_bank = source_pass(model, prefix, changed)
        for method in METHODS:
            altered = query_pass(
                model, altered_bank, prefix_length=3, block_size=4, method=method
            )
            delta = (base[method][: i + 1] - altered[: i + 1]).abs().max().item()
            max_leak = max(max_leak, delta)
            torch.testing.assert_close(
                base[method][: i + 1], altered[: i + 1], atol=1e-7, rtol=0
            )
    model = model.to(torch.bfloat16)
    bank = source_pass(model, prefix, clean)
    for method in METHODS:
        prediction = query_pass(
            model, bank, prefix_length=3, block_size=4, method=method
        )
        assert torch.isfinite(prediction).all()
    return dict(
        one_layer_max_logit_error=error,
        three_layer_max_leakage=max_leak,
        bf16_methods_checked=list(METHODS),
    )


def metrics(
    reference: torch.Tensor, prediction: torch.Tensor, clean: torch.Tensor
) -> dict:
    logp, logq = reference.log_softmax(-1), prediction.log_softmax(-1)
    target = clean[:, None]
    return dict(
        kl=(logp.exp() * (logp - logq)).sum(-1).cpu().tolist(),
        target_logprob_error=(logq.gather(-1, target) - logp.gather(-1, target))
        .flatten()
        .cpu()
        .tolist(),
        argmax_agree=(reference.argmax(-1) == prediction.argmax(-1))
        .float()
        .cpu()
        .tolist(),
        exact_target_logprob=logp.gather(-1, target).flatten().cpu().tolist(),
    )


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[4, 16, 32])
    parser.add_argument("--self-test-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tests = self_test(args.model)
    (out / "self_test.json").write_text(json.dumps(tests, indent=2) + "\n")
    print("Self tests passed:", tests, flush=True)
    if args.self_test_only:
        return
    assert args.dataset and args.samples > 0 and all(b > 0 for b in args.block_sizes)
    assert not (out / "rows.jsonl").exists(), "Use a fresh output directory"
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    ds = Dataset.from_file(args.dataset)
    cases = []
    for row_id, row in enumerate(ds):
        answer = tokenizer(row["answer"], add_special_tokens=False)["input_ids"]
        if len(answer) < 32 + max(args.block_sizes):
            continue
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["question"]}],
            tokenize=True,
            add_generation_prompt=True,
        )
        if len(prompt) + 32 + max(args.block_sizes) > 512:
            continue
        cases.append(
            dict(
                row_id=row_id,
                question=row["question"],
                answer=row["answer"],
                prefix_ids=prompt + answer[:32],
                clean_ids=answer[32 : 32 + max(args.block_sizes)],
            )
        )
        if len(cases) == args.samples:
            break
    assert len(cases) == args.samples
    (out / "inputs.json").write_text(json.dumps(cases, indent=2) + "\n")
    model_dir = Path(args.model)
    manifest = dict(
        model=args.model,
        dataset=args.dataset,
        samples=args.samples,
        block_sizes=args.block_sizes,
        methods=METHODS,
        dtype="bfloat16",
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        hashes={
            str(p): file_hash(p)
            for p in [
                Path(__file__),
                Path(args.dataset),
                out / "inputs.json",
                model_dir / "config.json",
                model_dir / "modeling_llada.py",
                model_dir / "configuration_llada.py",
                model_dir / "tokenizer.json",
            ]
        },
        weights={
            p.name: dict(
                size=p.stat().st_size,
                mtime_ns=p.stat().st_mtime_ns,
                resolved=str(p.resolve()),
            )
            for p in model_dir.glob("*.safetensors")
        },
    )
    assert manifest["weights"]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    model = (
        AutoModel.from_pretrained(
            args.model,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
        )
        .eval()
        .cuda()
    )
    assert (
        not model.config.flash_attention
        and model.config.rope
        and not model.config.alibi
    )
    assert model.config.block_group_size == 1 and not model.config.input_emb_norm
    assert model.config.block_type == "llama" and not model.config.weight_tying
    for block in model.model.transformer.blocks:
        assert block.flash_attn_func is None
    # Warm up native and all custom attention shapes on the first case.
    first_prefix = torch.tensor(cases[0]["prefix_ids"], device="cuda")
    first_clean = torch.tensor(cases[0]["clean_ids"], device="cuda")
    warm_bank = source_pass(model, first_prefix, first_clean)
    for method in METHODS:
        query_pass(
            model,
            warm_bank,
            prefix_length=first_prefix.numel(),
            block_size=first_clean.numel(),
            method=method,
        )
    with select_logits(model, slice(-1, None)):
        model(torch.cat((first_prefix, first_clean))[None])
    del warm_bank
    rows = []
    for case in cases:
        prefix = torch.tensor(case["prefix_ids"], device="cuda")
        for b in args.block_sizes:
            clean = torch.tensor(case["clean_ids"][:b], device="cuda")
            reference, exact_seconds = timed(lambda: exact_passes(model, prefix, clean))
            bank, source_seconds = timed(lambda: source_pass(model, prefix, clean))
            for method in METHODS:
                prediction, query_seconds = timed(
                    lambda: query_pass(
                        model,
                        bank,
                        prefix_length=prefix.numel(),
                        block_size=b,
                        method=method,
                    )
                )
                result = dict(
                    row_id=case["row_id"],
                    block_size=b,
                    method=method,
                    prefix_length=prefix.numel(),
                    exact_seconds=exact_seconds,
                    source_seconds=source_seconds,
                    query_seconds=query_seconds,
                    **metrics(reference, prediction, clean),
                )
                rows.append(result)
                with (out / "rows.jsonl").open("a") as stream:
                    stream.write(json.dumps(result) + "\n")
            # Real-checkpoint leakage test, all suffixes of the first case's B=4 block.
            if case is cases[0] and b == 4:
                leakage = []
                baseline = {
                    m: query_pass(
                        model,
                        bank,
                        prefix_length=prefix.numel(),
                        block_size=b,
                        method=m,
                    )
                    for m in METHODS
                }
                for i in range(b):
                    changed = clean.clone()
                    changed[i:] = (changed[i:] + 137) % 100000
                    changed_bank = source_pass(model, prefix, changed)
                    for method in METHODS:
                        altered = query_pass(
                            model,
                            changed_bank,
                            prefix_length=prefix.numel(),
                            block_size=b,
                            method=method,
                        )
                        delta = (
                            (baseline[method][: i + 1] - altered[: i + 1])
                            .abs()
                            .max()
                            .item()
                        )
                        assert delta == 0.0, (method, i, delta)
                        leakage.append(
                            dict(method=method, boundary=i, max_logit_change=delta)
                        )
                (out / "checkpoint_leakage.json").write_text(
                    json.dumps(leakage, indent=2) + "\n"
                )
            del prediction, reference
            print(f"Completed row={case['row_id']} block={b}", flush=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["block_size"], row["method"])].append(row)
    summary = []
    for (b, method), group in sorted(grouped.items()):
        kl = torch.tensor([v for row in group for v in row["kl"]])
        errors = torch.tensor([v for row in group for v in row["target_logprob_error"]])
        agreement = torch.tensor([v for row in group for v in row["argmax_agree"]])
        exact_time = sum(row["exact_seconds"] for row in group)
        merge_time = sum(row["source_seconds"] + row["query_seconds"] for row in group)
        summary.append(
            dict(
                block_size=b,
                method=method,
                tokens=len(kl),
                mean_kl=kl.mean().item(),
                mean_abs_logprob_error=errors.abs().mean().item(),
                p95_abs_logprob_error=errors.abs().quantile(0.95).item(),
                mean_signed_logprob_error=errors.mean().item(),
                argmax_agreement=agreement.mean().item(),
                exact_seconds=exact_time,
                merge_seconds=merge_time,
                measured_speedup=exact_time / merge_time,
            )
        )
    assert len(rows) == args.samples * len(args.block_sizes) * len(METHODS)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
