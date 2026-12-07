# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Regression for paged sparse MQA scheduling across 32/36 AI cores."""

import importlib

import pytest
import torch


@pytest.mark.parametrize("cores", [32, 36])
@pytest.mark.parametrize("rows", [64, 73])
@torch.inference_mode()
def test_paged_sparse_mqa(cores, rows):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "Ascend950" not in torch.npu.get_device_name():
        pytest.skip("requires Ascend 950")
    if cores > torch.npu.get_device_properties(0).cube_core_num:
        pytest.skip(f"requires {cores} AI cores")
    dg = importlib.import_module("vllm_ascend.third_party.deep_gemm")
    page, block, capacity, context = 128, 8, 128, 2048
    heads, dim = 32, 128
    generator = torch.Generator().manual_seed(24487)
    pages = rows * (context // page)
    table = torch.randperm(pages, generator=generator).to(torch.int32).view(rows, -1)
    candidates = torch.arange(capacity, dtype=torch.int32).repeat(rows, 1) * 2
    tokens = (candidates[:, :, None] * block + torch.arange(block)).flatten(1).long()
    codes = torch.randint(1, 8, (pages, page), generator=generator, dtype=torch.uint8)
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.bfloat16)[codes.long()]
    expected = values[table.gather(1, tokens // page).long(), tokens % page]
    # FP4 K varies by page/token; one-hot Q makes the expected logits exactly K[0].
    data = torch.zeros((pages, page, dim // 2), dtype=torch.uint8)
    data[:, :, 0] = codes
    scales = torch.full((pages, page, dim // 32), 127, dtype=torch.uint8)
    cache = torch.cat((data.flatten(1), scales.flatten(1)), dim=1).view(pages, page, 1, -1).npu()
    q = torch.zeros((rows, 1, heads, dim // 2), dtype=torch.int8)
    q[:, 0, 0, 0] = 2  # FP4 +1 in channel 0.
    q = (q.npu(), torch.full((rows * heads, 2), 0x7F7F, dtype=torch.int16).npu())
    weights = torch.zeros((rows, heads), dtype=torch.bfloat16)
    weights[:, 0] = 1
    weights = weights.npu()
    previous = dg.get_num_sms()
    try:
        dg.set_num_sms(cores)
        metadata = dg.get_paged_sparse_mqa_logits_metadata(
            torch.full((rows,), context, dtype=torch.int32).npu(),
            table.npu(),
            torch.arange(rows, dtype=torch.int32).npu(),
            page,
            candidates.npu(),
            torch.int8,
            block,
        )
        for _ in range(2):  # FIRST, then REUSE of the prepared KV snapshot.
            actual = dg.fp8_fp4_paged_sparse_mqa_logits(q, cache, weights, metadata, capacity, block)
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
            cache.zero_()
    finally:
        dg.set_num_sms(previous)
