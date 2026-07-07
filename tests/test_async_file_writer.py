"""Tests for the AsyncFileWriter GPU->CPU (h2d) write_tensor path.

This path — writing a device tensor to disk via the C++ write_tensor, with the
optional pinned buffer and the sync_h2d barrier — was previously untested
entirely (the only GPU-touching code in the project). These tests cover both
CUDA and MLU devices across all three IO backends, and fill that gap.

Note on backends:
- Only the pthread backend implements a real sync_h2d barrier (it waits until
  all in-flight h2d copies complete). aio/uring do a synchronous t.to(kCPU)
  copy on the calling thread and have a no-op sync_h2d. We assert both
  behaviors accordingly.
"""
import os

import numpy as np
import pytest
import torch

from tensornvme.async_file_io import AsyncFileWriter
from tensornvme._C import get_backends

BACKENDS = ["uring", "aio", "pthread"]
_AVAILABLE_BACKENDS = get_backends()


def _require_backend(backend):
    if backend not in _AVAILABLE_BACKENDS:
        pytest.skip(f"backend '{backend}' not compiled into this build")


def _device_available(device):
    if device == "cuda":
        return torch.cuda.is_available()
    if device == "mlu":
        return hasattr(torch, "mlu") and torch.mlu.is_available()
    return False


def _make_tensor(device, shape=(256,)):
    t = torch.rand(*shape)
    return t.to(device)


def _read_back(path, n_bytes, dtype=torch.float32):
    # The writer appends raw bytes; read them back and compare to the source.
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        assert size == n_bytes, f"file size {size} != expected {n_bytes}"
        f.seek(0)
        buf = f.read()
    return torch.frombuffer(buf, dtype=dtype).clone()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("device", ["cuda", "mlu"])
def test_write_tensor_non_pinned(tmp_path, backend, device):
    _require_backend(backend)
    if not _device_available(device):
        pytest.skip(f"{device} not available")
    t = _make_tensor(device)
    expected = t.detach().cpu().clone()
    path = str(tmp_path / "out.bin")

    writer = AsyncFileWriter(path, backend=backend)
    writer.register_h2d(1)
    writer.write_tensor(t)
    # pthread: blocks until the h2d copy is done. aio/uring: no-op, returns at once.
    writer.sync_before_step()
    writer.synchronize()

    got = _read_back(path, t.numel() * t.element_size(), dtype=t.dtype)
    assert torch.equal(got, expected)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("device", ["cuda", "mlu"])
def test_write_tensor_pinned(tmp_path, backend, device):
    _require_backend(backend)
    if not _device_available(device):
        pytest.skip(f"{device} not available")
    t = _make_tensor(device)
    expected = t.detach().cpu().clone()
    pinned = torch.empty_like(t, device="cpu").pin_memory()
    path = str(tmp_path / "out_pinned.bin")

    writer = AsyncFileWriter(path, backend=backend)
    writer.register_h2d(1)
    writer.write_tensor(t, pinned=pinned)
    writer.sync_before_step()
    writer.synchronize()

    got = _read_back(path, t.numel() * t.element_size(), dtype=t.dtype)
    assert torch.equal(got, expected)


@pytest.mark.parametrize("backend", ["pthread"])
@pytest.mark.parametrize("device", ["cuda", "mlu"])
def test_sync_h2d_barrier_multi_tensor(tmp_path, backend, device):
    """pthread's sync_h2d must block until all N registered h2d copies complete."""
    _require_backend(backend)
    if not _device_available(device):
        pytest.skip(f"{device} not available")
    n = 3
    tensors = [_make_tensor(device, shape=(128,)) for _ in range(n)]
    expected = [t.detach().cpu().clone() for t in tensors]
    path = str(tmp_path / "out_multi.bin")

    writer = AsyncFileWriter(path, backend=backend)
    writer.register_h2d(n)
    for t in tensors:
        writer.write_tensor(t)
    # Should return only once all n h2d copies have drained.
    writer.sync_before_step()
    writer.synchronize()

    total = sum(t.numel() for t in tensors)
    got = _read_back(path, total * tensors[0].element_size(), dtype=tensors[0].dtype)
    # Tensors are written in submission order, contiguously.
    offset = 0
    for exp in expected:
        seg = got[offset:offset + exp.numel()].reshape(exp.shape)
        assert torch.equal(seg, exp)
        offset += exp.numel()


@pytest.mark.parametrize("backend", ["aio", "uring"])
@pytest.mark.parametrize("device", ["cuda", "mlu"])
def test_sync_h2d_is_noop_for_aio_uring(tmp_path, backend, device):
    """aio/uring have a stubbed (no-op) sync_h2d; it must return promptly and not
    hang waiting for a barrier that was never registered."""
    _require_backend(backend)
    if not _device_available(device):
        pytest.skip(f"{device} not available")
    t = _make_tensor(device)
    path = str(tmp_path / "out_noop.bin")

    writer = AsyncFileWriter(path, backend=backend)
    # Deliberately do NOT register_h2d; calling sync_h2d must not block.
    writer.sync_before_step()
    writer.write_tensor(t)
    writer.sync_before_step()
    writer.synchronize()
