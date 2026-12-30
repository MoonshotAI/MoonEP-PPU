"""Check the physical communication budget in eager mode and graph replay."""

from collections import Counter

import pytest
import torch

from moonep import api
from moonep._jit import launch


def test_jit_requires_warmup_before_capture(dist_env):
    # A distinct specialization keeps the first launch cold in this process,
    # even if another rank has already populated the shared disk cache.
    sm = torch.empty(8, dtype=torch.int32, device="cuda")
    size = torch.empty_like(sm)

    def record():
        launch("record_placement", (256,), (sm, size), header="placement",
               blocks=8, threads=256)

    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        size.zero_()
        with pytest.raises(RuntimeError, match="warm"):
            record()

    record()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        record()
    size.zero_()
    graph.replay()
    assert size.tolist() == [8] * 8


@pytest.mark.parametrize("threads,bpm,cooperative", [
    (512, 1, True), (1024, 1, True), (512, 1, False), (512, 4, False),
])
def test_dual_die_placement(dist_env, threads, bpm, cooperative):
    sms, _ = api._sm_budget(None)
    assert sms == 8
    blocks = sms * bpm
    sm = torch.empty(blocks, dtype=torch.int32, device="cuda")
    size = torch.empty_like(sm)

    def record():
        launch("record_placement", (threads,), (sm, size), header="placement",
               blocks=blocks, threads=threads, bpm=bpm, cooperative=cooperative)

    def check():
        assert size.tolist() == [blocks] * blocks
        counts = Counter(sm.tolist())
        assert all(0 <= index < 40 for index in counts)
        assert sum(index < 20 for index in counts) == 4
        assert sum(index >= 20 for index in counts) == 4
        assert sorted(Counter(index // 4 for index in counts).values()) == [2, 2, 2, 2]
        assert set(counts.values()) == {bpm}

    record()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        record()
    for _ in range(3):
        sm.fill_(-1)
        size.zero_()
        graph.replay()
        check()
