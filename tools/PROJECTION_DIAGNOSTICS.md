# Checking the Mamba input-projection boundary

Replacing an `nn.Linear` module does not guarantee that its `forward` runs.
Mamba `v1.2.0.post1`, pinned by this repository, reads `in_proj.weight` directly
in full-sequence forward, before choosing its fast or slow scan path. A replacement
with a callable or absent `.weight` fails; a floating shadow can silently keep the
original floating matmul. The other raw-weight sites and RCPS LM head require
separate checks. This tool deliberately covers only `in_proj` dispatch.

From the repository root, in an already working model environment:

```python
from tools.projection_diagnostics import (
    InputProjectionTrace, input_projection_contract, parameter_aliases,
)

# model and batch are supplied by the caller. No loading or conversion here.
before = parameter_aliases(model)
print(input_projection_contract(model))
with InputProjectionTrace(model) as trace:
    output = model(**batch)
print(trace.report())
assert parameter_aliases(model) == before
```

`bypassed` means every completed owner call skipped the projection module;
`called` means each invoked it; `mixed` means both happened. `unobserved` is not
a success. If an owner raises, the trace reports `incomplete` and removes its
hooks when leaving the context. Caught failures do not block later serial calls. Direct
`.forward(...)` calls, compiled graphs, concurrent/recursive calls, and replacing
modules while tracing are unsupported. Use `module(...)` in eager serial execution.
The diagnostic must not be left enabled for timing.

This does **not** establish integer kernel dispatch, correct conversion, scan
compatibility, or performance. The preflight's `raw_weight_candidate` says only
that `.weight` is a floating Tensor. It does not certify shape/device/dtype or
rule out dequantization. Tensor subclasses may implement their own dispatch.
`parameter_aliases` records identical parameter objects, including duplicate
module paths, not merely equal values or storage-sharing views. Packed storage,
scales and temporary floating shadows need backend-specific accounting.

BiMamba ties `in_proj` and `out_proj` parameter objects across directions.
RCPS calls the same BiMamba twice with transformed channel halves. Inventory
aliases before/after conversion; sharing only values is insufficient. Released
Hugging Face code also restores these ties during `tie_weights`; audit the actual
checkpoint revision, not just this repository. Embedding/head ties are separately
visible in `parameter_aliases`. No module or parameter is replaced by this tool.

## CPU regression checks

The tests do not import the Caduceus package initializer (which requires Mamba)
and need only PyTorch, pytest and einops. To exercise the exact pinned Mamba
input-projection source without importing CUDA extensions:

```bash
curl -fL https://raw.githubusercontent.com/state-spaces/mamba/34076d664838588a3c97727b263478ab9f621a07/mamba_ssm/modules/mamba_simple.py -o /tmp/mamba_simple.py
# Inspect downloaded code before execution. Expected SHA-256:
# dc035a4dcfbc9f9809e2bb60764f7bfe38259b6397968399fc33cad159300a43
sha256sum /tmp/mamba_simple.py
MAMBA_SIMPLE_SOURCE=/tmp/mamba_simple.py OMP_NUM_THREADS=1 \
  python -m pytest -q tests/test_projection_diagnostics.py
```

The source-backed tests execute the reviewed `Mamba` class with downstream
convolution/scan sentinels. Their captured tensor is a projection output, **not a
Mamba/model output**. They cover the original raw-weight failure, floating
restructuring control in FP32/FP16/BF16, short/odd lengths, bias, BiMamba ties
and RC reuse. These CPU dtype checks do not establish CUDA scan support. Without
`MAMBA_SIMPLE_SOURCE`, those integration tests skip explicitly. The shared packed
CPU-module test validates only the wrapper algebra: it does not quantize Caduceus
or prove biological task quality. CPU tests were run with PyTorch 2.2.0+cpu,
einops 0.7.0, pytest 8.3.5 and NumPy 1.26.4.

A future packed adapter should intercept the actual projection operation, preserve
ties once per shared object, and return floating activations in a supported scan
dtype/layout. Retain optimized convolution/scan/norm initially. Compare unchanged
floating, identical floating restructuring, and genuinely packed execution on the
same entry point. Verify actual kernel dispatch and storage; test RC-aligned and
biological outputs before making memory or speed claims.
