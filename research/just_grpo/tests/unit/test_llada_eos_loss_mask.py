# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Post-EOS targets are excluded from both losses without shortening the canvas."""

import pytest
import torch
from block_diffusion.full_canvas import FullCanvasLayout
from block_diffusion.positive_diffusion import (
    PositiveDiffusionConfig,
    PositiveDiffusionLoss,
    build_positive_diffusion_level,
    scorable_response_mask,
)
from just_grpo.algorithms.llada_schedule import (
    LLaDAJustGRPOSchedule,
    make_llada_training_data_preparer,
)

from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


def prepare_batch(answers, masks=None):
    # Prompt EOS and appended feedback must not affect response boundaries.
    prompt = [126348, 2]
    ids = torch.tensor([prompt + answer + [126081, 9] for answer in answers])
    mask = torch.zeros_like(ids, dtype=torch.float32)
    mask[:, 2:6] = 1 if masks is None else torch.tensor(masks)
    data = BatchedDataDict(
        input_ids=ids,
        input_lengths=torch.full((len(answers),), 8),
        token_mask=mask,
        sample_mask=torch.ones(len(answers)),
    )
    logs = [
        [
            {"role": "user", "token_ids": torch.tensor(prompt)},
            {"role": "assistant", "token_ids": torch.tensor(answer)},
            {"role": "environment", "token_ids": torch.tensor([126081, 9])},
        ]
        for answer in answers
    ]
    make_llada_training_data_preparer([], canvas_length=4)(data, logs, 0)
    assert torch.equal(data["input_ids"], ids)
    assert data["input_lengths"].tolist() == [6] * len(answers)
    return data


@pytest.mark.parametrize("end_id", [126081, 126348])
@pytest.mark.parametrize("position", [0, 1, 3, None])
def test_first_end_marker_retained_with_full_canvas(end_id, position):
    answer = [3, 4, 5, 6]
    if position is not None:
        answer[position] = end_id
    data = prepare_batch([answer])
    count = 4 if position is None else position + 1
    assert data["token_mask"][0].tolist() == [0, 0] + [1] * count + [0] * (6 - count)
    schedule = LLaDAJustGRPOSchedule(data, canvas_length=4)
    assert schedule.layout.canvas_mask.sum() == 4
    assert schedule.layout.base["prompt_lengths"].tolist() == [2]
    assert (
        sum(level["token_mask"].sum() for level in schedule.iter_levels(data)) == count
    )


def test_masked_out_first_eos_still_ends_targets_and_preserves_existing_weights():
    data = prepare_batch([[3, 126348, 126081, 6]], [[0.5, 0, 1, 1]])
    assert data["token_mask"].tolist() == [[0, 0, 0.5, 0, 0, 0, 0, 0]]


@pytest.mark.parametrize(
    "selection,weighted", [("advantage", False), ("all", True), ("advantage", True)]
)
def test_grpo_and_diffusion_gradients_exclude_post_eos(selection, weighted):
    data = prepare_batch([[3, 126348, 5, 6], [126081, 4, 5, 6]])
    data["advantages"] = torch.tensor([[2.0], [-1.0]]).expand_as(data["input_ids"])
    data["generation_logprobs"] = torch.full_like(data["token_mask"], -1.0)
    denominator = scorable_response_mask(data, []).sum()
    assert denominator == 3  # Two targets in row 0, EOS alone in row 1.

    scores = torch.full_like(data["token_mask"], -1.0, requires_grad=True)
    pg = ClippedPGLossFn(
        ClippedPGLossConfig(force_on_policy_ratio=True, reference_policy_kl_penalty=0)
    )
    schedule = LLaDAJustGRPOSchedule(data, canvas_length=4)
    pg_loss = sum(
        pg(
            data=level,
            global_valid_seqs=torch.tensor(2),
            global_valid_toks=denominator,
            next_token_logprobs=scores,
            shift_labels=False,
        )[0]
        for level in schedule.iter_levels(data)
    )
    pg_loss.backward()
    expected = -data["advantages"] * data["token_mask"] / denominator
    torch.testing.assert_close(scores.grad, expected)

    config = PositiveDiffusionConfig(
        mask_token_id=126336,
        block_size=4,
        weight=1,
        positive_samples=selection,
        advantage_weighted=weighted,
        mask_probability_min=1,
        mask_probability_max=1,
    )
    level, count = build_positive_diffusion_level(
        data,
        config,
        pad_token_id=126081,
        padded_width=8,
        stop_token_ids=[],
        generator=torch.Generator().manual_seed(42),
        layout=FullCanvasLayout(data, canvas_length=4),
    )
    assert count == denominator
    # Unscored post-EOS tokens stay MASK context, not visible answer leakage.
    assert level["masked_indices"][0, 4:6].all()
    assert level["masked_indices"][1, 3:6].all()
    scores = torch.full_like(data["token_mask"], -1.0, requires_grad=True)
    loss, _ = PositiveDiffusionLoss(config)(
        level,
        torch.tensor(2),
        count,
        next_token_logprobs=scores,
        shift_labels=False,
    )
    loss.backward()
    weights = data["advantages"] if weighted else torch.ones_like(scores)
    if selection == "advantage":
        weights = weights * (data["advantages"] > 0)
    expected = -weights * data["token_mask"] / count
    torch.testing.assert_close(scores.grad, expected)
