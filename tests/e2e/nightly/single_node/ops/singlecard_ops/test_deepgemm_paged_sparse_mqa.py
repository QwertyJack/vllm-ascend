# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Paged sparse MQA coverage for the bundled Ascend backend."""

import importlib

import pytest
import torch


@pytest.fixture(scope="module")
def deepgemm():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires Ascend 950")
    if "Ascend950" not in torch.npu.get_device_name():
        pytest.skip("requires Ascend 950")
    return importlib.import_module("vllm_ascend.third_party.deep_gemm")


def make_case(rows=64, context=4097, block=8, page=128, capacity=128, fp4=True, mixed=False, group=1):
    """One-hot Q gives an independent CPU reference for arbitrary paged K."""
    generator = torch.Generator().manual_seed(24487)
    heads, dim = 32, 128
    data_bytes = dim // 2 if fp4 else dim
    owners = torch.arange(rows, dtype=torch.int32) // group
    requests = int(owners[-1]) + 1
    pages_per_request = (context + group - 1 + page - 1) // page
    num_pages = requests * pages_per_request
    table = torch.randperm(num_pages, generator=generator).to(torch.int32).view(requests, pages_per_request)
    table = table[owners.long()].contiguous()
    lengths = torch.full((rows,), context, dtype=torch.int32)
    if mixed:
        choices = torch.tensor([0, 1, block - 1, page + 1, context], dtype=torch.int32)
        lengths = choices[owners.long() % len(choices)] + torch.arange(rows, dtype=torch.int32) % group
    codes = torch.randint(1, 8, (num_pages, page, 8), generator=generator)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    values = lut[codes]
    scales = torch.randint(123, 128, (num_pages, page, 4), generator=generator, dtype=torch.uint8)
    data = torch.zeros((num_pages, page, data_bytes), dtype=torch.uint8)
    q = torch.zeros((rows, 1, heads, data_bytes), dtype=torch.uint8)
    for head in range(8):
        channel = (head // 2) * 32 + head % 2
        if fp4:
            data[:, :, channel // 2] |= (codes[:, :, head] << (4 * (channel % 2))).to(torch.uint8)
            q[:, 0, head, channel // 2] = 2 << (4 * (channel % 2))
        else:
            data[:, :, channel] = values[:, :, head].to(torch.float8_e4m3fn).view(torch.uint8)
            q[:, 0, head, channel] = torch.tensor(1.0).to(torch.float8_e4m3fn).view(torch.uint8)
    cache = torch.cat((data.flatten(1), scales.flatten(1)), dim=1).view(num_pages, page, 1, data_bytes + 4)
    candidates = torch.zeros((rows, capacity), dtype=torch.int32)
    for row in range(rows):
        count = (int(lengths[row]) + block - 1) // block
        selected = torch.randperm(count, generator=generator)[:capacity].sort().values
        candidates[row, : len(selected)] = selected.to(torch.int32)
    tokens = (candidates[:, :, None] * block + torch.arange(block)).flatten(1).long()
    physical = table.gather(1, tokens // page).long()
    offsets = tokens % page
    expected = torch.zeros_like(tokens, dtype=torch.bfloat16)
    for head in range(8):
        value = values[physical, offsets, head] * torch.exp2(scales[physical, offsets, head // 2].float() - 127)
        expected = (expected.float() + value * (1 << head)).to(torch.bfloat16)
    valid = torch.arange(capacity * block)[None] < torch.minimum(lengths[:, None], torch.tensor(capacity * block))
    # The final selected block may be partial even when the selection is sparse.
    valid &= tokens < lengths[:, None]
    weights = torch.zeros((rows, heads), dtype=torch.bfloat16)
    weights[:, :8] = 2 ** torch.arange(8)
    q = q.view(torch.int8 if fp4 else torch.float8_e4m3fn)
    sf = torch.full((rows * heads, 2), 0x7F7F, dtype=torch.int16)
    return dict(
        q=(q.npu(), sf.npu()),
        kv_cache=cache.npu(),
        weights=weights.npu(),
        context_lens=lengths.npu(),
        block_table=table.npu(),
        indices=owners.npu(),
        candidates=candidates.npu(),
        block=block,
        page=page,
        capacity=capacity,
        expected=expected,
        valid=valid,
    )


def prepare(dg, case):
    return dg.get_paged_sparse_mqa_logits_metadata(
        case["context_lens"],
        case["block_table"],
        case["indices"],
        case["page"],
        case["candidates"],
        case["q"][0].dtype,
        case["block"],
    )


def compute(dg, case, metadata):
    return dg.fp8_fp4_paged_sparse_mqa_logits(
        case["q"],
        case["kv_cache"],
        case["weights"],
        metadata,
        case["capacity"],
        case["block"],
    )


@pytest.mark.parametrize("cores", [32, 36])
@pytest.mark.parametrize(
    "rows,block,page,fp4,mixed,group",
    [
        (1, 8, 128, True, False, 1),
        (64, 8, 128, True, False, 1),
        (65, 8, 128, True, True, 1),
        (73, 16, 64, True, True, 3),
        (64, 8, 128, False, False, 1),
    ],
)
@torch.inference_mode()
def test_paged_sparse_mqa(deepgemm, cores, rows, block, page, fp4, mixed, group):
    previous = deepgemm.get_num_sms()
    if cores > torch.npu.get_device_properties(0).cube_core_num:
        pytest.skip(f"requires {cores} AI cores")
    case = make_case(rows=rows, block=block, page=page, fp4=fp4, mixed=mixed, group=group)
    try:
        deepgemm.set_num_sms(cores)
        metadata = prepare(deepgemm, case)
        first = compute(deepgemm, case, metadata)
        reuse = compute(deepgemm, case, metadata)
        torch.npu.synchronize()
        valid = case["valid"]
        torch.testing.assert_close(first.cpu()[valid], case["expected"][valid], rtol=0, atol=0)
        torch.testing.assert_close(reuse.cpu()[valid], case["expected"][valid], rtol=0, atol=0)
        # REUSE reads the prepared KV snapshot, including on cores beyond 32.
        case["kv_cache"].zero_()
        snapshot = compute(deepgemm, case, metadata)
        torch.testing.assert_close(snapshot.cpu()[valid], case["expected"][valid], rtol=0, atol=0)
    finally:
        deepgemm.set_num_sms(previous)
