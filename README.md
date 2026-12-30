# MoonEP for PPU

MoonEP balances expert-parallel computation in mixture-of-experts (MoE)
models by replicating busy experts across PPUs. By default, each rank
processes exactly `S × K` rows before padding, where `S` is the input token
count per rank and `K` is the number of experts selected per token.

[Get started](#build-and-test) · [API Usage](#api-usage) · [Benchmarks](#performance)

## Updates

- **[2026/12]** Introduced MoonEP for PPU

## Performance

See [BENCH_M890P.md](benchmarks/BENCH_M890P.md) for performance results on M890P PPUs.

## Build and test

Start with Linux, Python 3.10 or later, PPU-enabled PyTorch and the PPU SDK
(tested with 2.2). Use a separate environment from the CUDA package because
both import as `moonep`. From the repository root, install MoonEP and run
a smoke test on two PPUs.

```bash
export PPU_SDK="${PPU_SDK:-/usr/local/PPU_SDK}"
source "$PPU_SDK/envsetup.sh"
python -m pip install setuptools wheel pytest
python -m pip install --use-pep517 --no-build-isolation -e .
python -m torch.distributed.run --master-addr=127.0.0.1 --master-port=29500 --nproc-per-node=2 \
  -m pytest -q 'tests/test_e2e.py::test_uneven_experts[one-per-rank]'
```

Keep the SDK available at runtime. MoonEP uses `hgcc` to compile kernels
on first use. Warm up each shape and launch configuration before graph
capture. MoonEP uses up to eight SMs for communication by default. Set
`num_sms` when creating the `Buffer` to change this budget.

## API Usage

This forward pass uses two ranks, one expert per rank, and top-1 routing.
After initializing the process group, each rank supplies its local expert
weights and a BF16 input `x` of shape `[S, H]`. The router provides the
expert IDs `topk_ids` of shape `[S, 1]` and the local token counts `counts`
of shape `[2]`, both in `int32`.

```python
from moonep import Buffer, ExpertPool, ExpertSpec

# Initialize once
buf = Buffer(
    S=S, H=H, K=1, E=2, num_ep_ranks=2,
    weight=ExpertSpec.from_tensors(gate, up, down), grad=None,
)
gate_pool, up_pool, down_pool = [
    ExpertPool(w.shape, w.dtype) for w in (gate, up, down)
]

# Dispatch tokens
rows, _, cu_seqlens, plan = buf.dispatch(
    x, topk_experts_sk=topk_ids, tokens_per_expert=counts,
)

# Prefetch replicated expert weights
buf.prefetch_weight(
    plan,
    local_gate_weight=gate, gate_prefetch_buffer=gate_pool,
    local_up_weight=up, up_prefetch_buffer=up_pool,
    local_down_weight=down, down_prefetch_buffer=down_pool,
)

# Run your expert computation
out = run_experts(
    rows, cu_seqlens,
    local_weights=(gate, up, down),
    replica_weights=(gate_pool.local, up_pool.local, down_pool.local),
)

# Combine outputs
y, _, _ = buf.combine(plan, out)

# Clean up at shutdown
buf.destroy()
```

`cu_seqlens` gives the end offset of each padded group, with local experts
first and replicas next. Supply your own `run_experts` and return a contiguous
BF16 tensor with the same shape as `rows`.

For training, see the [training example](tests/test_training_contract.py)
and [Buffer API](moonep/api.py).

## Acknowledgments

MoonEP draws on [MoonEP-for-sail](https://github.com/t-head/MoonEP-for-sail),
[DeepEP](https://github.com/deepseek-ai/DeepEP), [Echo](https://arxiv.org/abs/2603.07685),
[UltraEP](https://github.com/Dots-Infra/UltraEP) and AcclEP (Alibaba’s EP
communication library).

## License

[MIT](LICENSE)

## Citation

```bibtex
@misc{moonep2026,
  title={MoonEP: A Perfectly Balanced Expert Parallelism Library via Dynamic Redundant Experts},
  author={Yutian Chen, Cong Li, Yucheng Wang, Ming Wei},
  year={2026},
  publisher={GitHub},
  howpublished={\url{https://github.com/MoonshotAI/MoonEP}},
}
```
