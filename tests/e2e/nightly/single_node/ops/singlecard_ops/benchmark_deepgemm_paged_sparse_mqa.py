# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""BS=64 paged sparse MQA microbenchmark; run directly after building DeepGEMM."""

import argparse
import importlib
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu  # noqa: F401
from test_deepgemm_paged_sparse_mqa import compute, make_case, prepare


def measure(fn):
    calls_per_graph, replays_per_sample, sample_count = 10, 10, 7
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(calls_per_graph):
            fn()
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(sample_count):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(replays_per_sample):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (calls_per_graph * replays_per_sample))
    return dict(median_us=median(samples), samples_us=samples)


def measure_case(dg, cores, context):
    case = make_case(rows=64, context=context, capacity=2048)
    metadata = prepare(dg, case)
    valid = case["valid"]
    for _ in range(2):  # FIRST and REUSE both match the CPU reference.
        actual = compute(dg, case, metadata)
        torch.testing.assert_close(actual.cpu()[valid], case["expected"][valid], rtol=0, atol=0)
    config = metadata._paged_sparse_mqa_state[0]

    def first_only():
        # Reset wrapper-owned state so every captured call includes KV preparation.
        metadata._paged_sparse_mqa_state = (config, True)
        return compute(dg, case, metadata)

    return dict(
        context=context,
        cores=cores,
        prepare=measure(lambda: prepare(dg, case)),
        first=measure(first_only),
        reuse=measure(lambda: compute(dg, case, metadata)),
        prepare_first=measure(lambda: compute(dg, case, prepare(dg, case))),
    )


@torch.inference_mode()
def benchmark(dg, cores, output):
    dg.set_num_sms(cores)
    print(f"Module: {dg.__file__}; AI cores: {dg.get_num_sms()}", flush=True)
    results = []
    for context in (8192, 32768, 65536, 131072):
        result = measure_case(dg, cores, context)
        results.append(result)
        print(json.dumps(result), flush=True)
        output.write_text(json.dumps(results, indent=2) + "\n")
        torch.npu.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cores", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    benchmark(importlib.import_module("vllm_ascend.third_party.deep_gemm"), args.cores, args.output)
