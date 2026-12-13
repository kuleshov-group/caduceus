"""CPU-only contract tests; no checkpoints, convolution, or selective scan.

Set MAMBA_SIMPLE_SOURCE to a reviewed mamba_simple.py. The integration fixture
compiles just its Mamba class, replacing downstream CUDA calls with sentinels.
"""
import ast
import importlib.util
import math
import os
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange, repeat

ROOT = Path(__file__).resolve().parents[1]

def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

diag = load_file('projection_diagnostics', ROOT / 'tools/projection_diagnostics.py')
rcps = load_file('modeling_rcps_cpu', ROOT / 'caduceus/modeling_rcps.py')


class Owner(nn.Module):
    def __init__(self, raw=True):
        super().__init__()
        self.in_proj = nn.Linear(4, 8)
        self.raw = raw

    def forward(self, x):
        return F.linear(x, self.in_proj.weight, self.in_proj.bias) if self.raw else self.in_proj(x)


@pytest.mark.parametrize('raw', [True, False])
def test_called_vs_bypassed_without_changing_output_or_aliases(raw):
    owner = Owner(raw)
    x = torch.randn(2, 3, 4)
    before = owner(x)
    with diag.InputProjectionTrace(owner) as trace:
        after = owner(x)
    assert torch.equal(before, after)
    assert trace.report()[0]['status'] == ('bypassed' if raw else 'called')
    assert not owner._forward_hooks and not owner._forward_pre_hooks
    assert not owner.in_proj._forward_pre_hooks


def test_mixed_unobserved_exception_and_cleanup():
    owner = Owner()
    with diag.InputProjectionTrace(owner) as trace:
        assert trace.report()[0]['status'] == 'unobserved'
        owner(torch.ones(1, 4))
        owner.raw = False
        owner(torch.ones(1, 4))
    assert trace.report()[0]['status'] == 'mixed'
    with pytest.raises(RuntimeError), diag.InputProjectionTrace(owner) as failed:
        owner(torch.ones(1, 7))
    assert failed.report()[0]['status'] == 'incomplete'
    assert not owner._forward_hooks and not owner.in_proj._forward_pre_hooks


def test_ties_and_shared_projection_not_double_counted():
    a, b = Owner(False), Owner(False)
    b.in_proj = a.in_proj
    model = nn.Sequential(a, b)
    aliases = diag.parameter_aliases(model)
    assert ['0.in_proj.weight', '1.in_proj.weight'] in aliases
    with diag.InputProjectionTrace(model) as trace:
        a(torch.ones(1, 4))
        b(torch.ones(1, 4))
    assert [r['calls_using_module'] for r in trace.report()] == [1, 1]
    assert diag.parameter_aliases(model) == aliases


def test_packed_weight_contract_without_unpacking():
    owner = Owner()
    owner.in_proj = torch.ao.quantization.quantize_dynamic(
        nn.Sequential(owner.in_proj), {nn.Linear}, dtype=torch.qint8)[0]
    report = diag.input_projection_contract(owner)[0]
    assert report['weight_kind'] == 'callable'
    assert not report['raw_weight_candidate']


@pytest.fixture
def mamba_boundary():
    source = os.environ.get('MAMBA_SIMPLE_SOURCE')
    if not source:
        pytest.skip('Set MAMBA_SIMPLE_SOURCE for the pinned-source boundary reproduction')
    tree = ast.parse(Path(source).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Mamba')
    captured = []
    def fast(xz, *args, **kwargs):
        captured.append(xz)
        return xz  # Boundary capture only, NOT a Mamba output.
    def conv(**kwargs):
        captured.append(kwargs['x'])
        raise StopIteration('slow-path input captured before convolution')
    ns = dict(torch=torch, nn=nn, F=F, math=math, rearrange=rearrange, repeat=repeat,
              causal_conv1d_fn=conv, mamba_inner_fn=fast)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), source, 'exec'), ns)
    return ns['Mamba'], captured


@pytest.mark.parametrize('length', [1, 3, 8])
@pytest.mark.parametrize('bias', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_actual_mamba_input_boundary_and_floating_control(mamba_boundary, length, bias, dtype):
    Mamba, captured = mamba_boundary
    torch.manual_seed(0)
    m = Mamba(d_model=8, d_state=2, bias=bias, dtype=dtype)
    x = torch.randn(2, length, 8, dtype=dtype)
    rtol, atol = {torch.float32: (1e-5, 1e-6), torch.float16: (1e-3, 1e-3),
                  torch.bfloat16: (1.6e-2, 8e-3)}[dtype]
    with diag.InputProjectionTrace(m) as trace:
        actual = m(x)
    # Identical floating module call/re-layout as a restructuring control.
    control = m.in_proj(x).transpose(1, 2)
    torch.testing.assert_close(actual, control, rtol=rtol, atol=atol)
    assert actual.dtype == dtype
    assert actual.shape == (2, 32, length)
    assert trace.report()[0]['status'] == 'bypassed'
    assert captured[0] is actual
    m.use_fast_path = False
    with pytest.raises(StopIteration):
        m(x)
    torch.testing.assert_close(captured[-1], control[:, :16], rtol=rtol, atol=atol)


def test_actual_mamba_packed_replacement_fails_before_kernel(mamba_boundary):
    Mamba, captured = mamba_boundary
    m = Mamba(d_model=8, d_state=2)
    m.in_proj = torch.ao.quantization.quantize_dynamic(
        nn.Sequential(m.in_proj), {nn.Linear}, dtype=torch.qint8)[0]
    with pytest.raises(TypeError, match='method'), diag.InputProjectionTrace(m) as trace:
        m(torch.randn(1, 3, 8))
    assert not captured
    assert trace.report()[0]['status'] == 'incomplete'


@pytest.mark.parametrize('length', [1, 3, 8])
def test_native_shared_frozen_quantization_preserves_rc_wrapper(length):
    # Non-model algebra test with a real CPU packed module. This is not a
    # Caduceus/Mamba packed integration or evidence of genomic task quality.
    torch.manual_seed(3)
    q = torch.ao.quantization.quantize_dynamic(
        nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4)),
        {nn.Linear}, dtype=torch.qint8)
    wrapped = rcps.RCPSWrapper(q)
    x = torch.randn(2, length, 8)
    rc = wrapped.rc
    torch.testing.assert_close(wrapped(x), rc(wrapped(rc(x))), rtol=0, atol=0)


def test_actual_bimamba_ties_and_rc_reuse(mamba_boundary):
    from typing import Optional
    Mamba, _ = mamba_boundary
    source = ROOT / 'caduceus/modeling_caduceus.py'
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BiMambaWrapper')
    ns = dict(nn=nn, Mamba=Mamba, Optional=Optional)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), 'exec'), ns)
    bi = ns['BiMambaWrapper'](d_model=8, d_state=2, bias=True)
    wrapped = rcps.RCPSWrapper(bi)
    aliases = diag.parameter_aliases(wrapped)
    for projection in ['in_proj', 'out_proj']:
        for parameter in ['weight', 'bias']:
            assert sorted([f'submodule.mamba_fwd.{projection}.{parameter}',
                           f'submodule.mamba_rev.{projection}.{parameter}']) in aliases
    with diag.InputProjectionTrace(wrapped) as trace:
        wrapped(torch.randn(1, 3, 16))
    assert [r['calls_bypassing_module'] for r in trace.report()] == [2, 2]
    assert diag.parameter_aliases(wrapped) == aliases
    # A conversion that silently clones tied parameters is detectable.
    bi.mamba_rev.in_proj.weight = nn.Parameter(bi.mamba_rev.in_proj.weight.detach().clone())
    assert len(diag.parameter_aliases(wrapped)) == len(aliases) - 1


def test_embedding_head_alias_inventory_is_unchanged():
    complement = {0: 3, 1: 2, 2: 1, 3: 0}
    embedding = rcps.RCPSEmbedding(4, 4, complement)
    head = rcps.RCPSLMHead(4, 4, complement)
    head.set_weight(embedding.weight)
    model = nn.Sequential(embedding, head)
    aliases = diag.parameter_aliases(model)
    assert ['0.embedding.weight', '1.lm_head.weight'] in aliases
    with diag.InputProjectionTrace(model) as trace:
        model(torch.tensor([[0, 1, 2]]))
    assert trace.report() == []  # The LM head is explicitly outside trace scope.
    assert diag.parameter_aliases(model) == aliases


def test_caught_owner_failure_does_not_block_next_valid_call():
    owner = Owner(False)
    with diag.InputProjectionTrace(owner) as trace:
        with pytest.raises(RuntimeError):
            owner(torch.ones(1, 7))
        actual = owner(torch.ones(1, 4))
    assert actual.shape == (1, 8)
    report = trace.report()[0]
    assert report['entered'] == 2 and report['completed'] == 1
    assert report['status'] == 'incomplete'
    assert not owner._forward_hooks


def test_floating_shadow_does_not_prove_replacement_dispatch():
    class Shadow(nn.Linear):
        def forward(self, x):
            raise AssertionError('Replacement forward must not execute on the raw path')
    owner = Owner()
    owner.in_proj = Shadow(4, 8)
    assert diag.input_projection_contract(owner)[0]['raw_weight_candidate']
    with diag.InputProjectionTrace(owner) as trace:
        owner(torch.ones(1, 4))
    assert trace.report()[0]['status'] == 'bypassed'
