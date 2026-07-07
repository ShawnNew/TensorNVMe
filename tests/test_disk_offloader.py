import torch
import pytest
from tensornvme import DiskOffloader
from tensornvme._C import get_backends

# Backends that were compiled into this build (a backend can be compiled out
# via DISABLE_URING/DISABLE_AIO/DISABLE_PTHREAD). Skip the parametrized case
# rather than fail when the backend is absent.
_AVAILABLE_BACKENDS = get_backends()


def _require_backend(backend):
    if backend not in _AVAILABLE_BACKENDS:
        pytest.skip(f"backend '{backend}' not compiled into this build")


@pytest.mark.parametrize('backend', ['uring', 'aio'])
def test_sync_io(backend):
    _require_backend(backend)
    x = torch.rand(2, 2)
    x_copy = x.clone()
    of = DiskOffloader('.', backend=backend)
    try:
        of.sync_read(x)
        assert False
    except RuntimeError:
        pass
    of.sync_write(x)
    assert x.storage().size() == 0
    of.sync_read(x)
    assert torch.equal(x, x_copy)


@pytest.mark.parametrize('backend', ['uring', 'aio'])
def test_async_io(backend):
    _require_backend(backend)
    x = torch.rand(2, 2)
    x_copy = x.clone()
    of = DiskOffloader('.', backend=backend)
    try:
        of.async_read(x)
        assert False
    except RuntimeError:
        pass
    of.async_write(x)
    # assert x.storage().size() > 0
    of.sync_write_events()
    assert x.storage().size() == 0
    of.sync_read(x)
    of.sync_read_events()
    assert torch.equal(x, x_copy)


@pytest.mark.parametrize('backend', ['uring', 'aio'])
def test_sync_vec_io(backend):
    _require_backend(backend)
    x = torch.rand(2, 2)
    y = torch.rand(2, 2, 2)
    x_copy = x.clone()
    y_copy = y.clone()
    of = DiskOffloader('.', backend=backend)
    try:
        of.sync_readv([x, y])
        assert False
    except RuntimeError:
        pass
    of.sync_writev([x, y])
    assert x.storage().size() == 0
    assert y.storage().size() == 0
    try:
        of.sync_readv(x)
        assert False
    except RuntimeError:
        pass
    try:
        of.sync_readv([y, x])
        assert False
    except RuntimeError:
        pass
    of.sync_readv([x, y])
    assert torch.equal(x, x_copy)
    assert torch.equal(y, y_copy)


@pytest.mark.parametrize('backend', ['uring', 'aio'])
def test_async_vec_io(backend):
    _require_backend(backend)
    x = torch.rand(2, 2)
    y = torch.rand(2, 2, 2)
    x_copy = x.clone()
    y_copy = y.clone()
    of = DiskOffloader('.', backend=backend)
    try:
        of.async_readv([x, y])
        assert False
    except RuntimeError:
        pass
    of.async_writev([x, y])
    # assert x.storage().size() > 0
    # assert y.storage().size() > 0
    of.sync_write_events()
    assert x.storage().size() == 0
    assert y.storage().size() == 0
    try:
        of.async_readv(x)
        assert False
    except RuntimeError:
        pass
    try:
        of.async_readv([y, x])
        assert False
    except RuntimeError:
        pass
    of.async_readv([x, y])
    of.sync_read_events()
    assert torch.equal(x, x_copy)
    assert torch.equal(y, y_copy)


if __name__ == '__main__':
    test_sync_io('uring')
    test_async_io('uring')
    test_sync_vec_io('uring')
    test_async_vec_io('uring')
