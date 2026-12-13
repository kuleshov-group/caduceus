"""Eager, single-threaded diagnostics for the Mamba input-projection boundary.

Importable without importing Caduceus or the CUDA Mamba extensions. These hooks
observe module dispatch, not integer kernels. Run on a representative complete
forward before and after conversion; remove hooks before timing or compilation.
"""
from collections import defaultdict

import torch
from torch import nn


def parameter_aliases(model):
    """Return parameter-object ties without collapsing duplicate module paths.

    Equal values and shared storage views are not parameter-object ties. Packed
    buffers/backend-owned weights are deliberately not counted as parameters.
    """
    groups = defaultdict(list)
    for name, parameter in model.named_parameters(remove_duplicate=False):
        groups[id(parameter)].append(name)
    return sorted(sorted(names) for names in groups.values() if len(names) > 1)


def input_projection_contract(model):
    """Inspect each distinct owner of an in_proj module without unpacking it.

    A floating Tensor weight is necessary for Mamba 1.2's raw matmul, but not
    sufficient for compatibility. In particular it does not prove packed GEMM.
    """
    result = []
    for name, owner in model.named_modules():
        projection = getattr(owner, 'in_proj', None)
        if not isinstance(projection, nn.Module):
            continue
        weight = getattr(projection, 'weight', None)
        if isinstance(weight, torch.Tensor):
            kind = 'floating_tensor' if weight.is_floating_point() else 'nonfloating_tensor'
        elif callable(weight):
            kind = 'callable'
        else:
            kind = 'missing_or_other'
        result.append({
            'owner': name, 'projection_type': type(projection).__qualname__,
            'weight_kind': kind,
            'raw_weight_candidate': kind == 'floating_tensor',
        })
    return result


class InputProjectionTrace:
    """Observe whether each successful owner call invokes in_proj.forward.

    Pass the entire backbone to include both BiMamba directions and the shared
    RCPS submodule. Parameter ties are never changed. Not thread-safe, recursive,
    compiled, or a profiler: use only eager, serial calls with fixed modules.
    Failed owner calls are reported as incomplete, not as evidence of bypass.
    """
    def __init__(self, model):
        self.model = model
        self._handles = []
        self._records = []
        self._entered = False

    def __enter__(self):
        if self._entered:
            raise RuntimeError('This trace is already active')
        self._entered = True
        self._records = []
        try:
            for name, owner in self.model.named_modules():
                projection = getattr(owner, 'in_proj', None)
                if not isinstance(projection, nn.Module):
                    continue
                record = dict(owner=name, entered=0, completed=0,
                              called=0, bypassed=0, active=False, calls=0)
                self._records.append(record)

                def begin(module, args, r=record):
                    if r['active']:
                        raise RuntimeError('Recursive or concurrent owner calls are unsupported')
                    r['entered'] += 1
                    r['active'], r['calls'] = True, 0

                def projected(module, args, r=record):
                    if r['active']:
                        r['calls'] += 1

                def finish(module, args, output, r=record):
                    r['completed'] += 1
                    r['called' if r['calls'] else 'bypassed'] += 1

                def cleanup(module, args, output, r=record):
                    r['active'] = False

                self._handles.append(owner.register_forward_pre_hook(begin))
                self._handles.append(projection.register_forward_pre_hook(projected))
                self._handles.append(owner.register_forward_hook(finish))
                self._handles.append(owner.register_forward_hook(cleanup, always_call=True))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._entered = False

    def report(self):
        result = []
        for r in self._records:
            if r['completed'] != r['entered']:
                status = 'incomplete'
            elif not r['completed']:
                status = 'unobserved'
            elif r['bypassed'] and r['called']:
                status = 'mixed'
            elif r['bypassed']:
                status = 'bypassed'
            else:
                status = 'called'
            result.append({
                'owner': r['owner'], 'entered': r['entered'],
                'completed': r['completed'], 'calls_using_module': r['called'],
                'calls_bypassing_module': r['bypassed'], 'status': status,
            })
        return result
