import ctypes
import os
from functools import partial
from typing import List, Optional

import torch
from torch import Tensor

from tensornvme._C import AsyncFileWriter as AsyncFileWriterC


class AsyncFileWriter:
    def __init__(self, path: str, n_entries: int = 16, backend=None, n_tasks: int = 0) -> None:
        # this still takes ram buffer, which may lead to OOM
        # self.f = open(path, "wb", buffering=0)
        self.fd = os.open(path, os.O_WRONLY | os.O_CREAT, mode=0o664)
        if backend is not None:
            self.io = AsyncFileWriterC(self.fd, n_entries, backend=backend, n_tasks=n_tasks)
        else:
            self.io = AsyncFileWriterC(self.fd, n_entries, n_tasks=n_tasks)
        self.offset = 0
        # must ensure the data is not garbage collected
        self.buffers = []
        # Dedicated h2d (GPU->CPU) communication stream, lazily created per
        # device kind (cuda / mlu). A single writer may see mixed-device
        # tensors, so we keep one stream per accelerator rather than a single
        # hard-coded torch.cuda.Stream().
        self._comm_streams = {}

    def write(self, data: bytes) -> int:
        ptr = ctypes.cast(data, ctypes.POINTER(ctypes.c_char))
        addr = ctypes.addressof(ptr.contents)
        self.buffers.append(data)  # append before callback is called
        self.io.write(
            addr, len(data), self.offset, partial(AsyncFileWriter.gc_callback, self.buffers, len(self.buffers) - 1)
        )
        self.offset += len(data)

        return len(data)

    def write_raw(self, py_ref: object, buffer: int, n_bytes: int, offset: int) -> None:
        self.buffers.append(py_ref)  # append before callback is called
        self.io.write(
            buffer, n_bytes, offset, partial(AsyncFileWriter.gc_callback, self.buffers, len(self.buffers) - 1)
        )
        self.offset += n_bytes

    def _comm_stream_for(self, tensor: Tensor):
        # Return (stream, context_manager) for the tensor's device, creating the
        # dedicated h2d stream lazily and caching it per device kind. CUDA uses
        # torch.cuda.Stream()/torch.cuda.stream(); MLU (Cambricon, registered via
        # torch_mlu) uses torch.mlu.Stream()/torch.mlu.stream(). CPU tensors use
        # no stream context.
        if tensor.is_cuda:
            kind = 'cuda'
        elif hasattr(torch, 'mlu') and getattr(tensor, 'is_mlu', False):
            kind = 'mlu'
        else:
            return None, None
        if kind not in self._comm_streams:
            if kind == 'cuda':
                self._comm_streams[kind] = torch.cuda.Stream()
            else:  # mlu
                self._comm_streams[kind] = torch.mlu.Stream()
        stream = self._comm_streams[kind]
        ctx = torch.cuda.stream(stream) if kind == 'cuda' else torch.mlu.stream(stream)
        return stream, ctx

    def write_tensor(self, tensor: Tensor, pinned: Optional[Tensor] = None) -> None:
        _, ctx = self._comm_stream_for(tensor)
        def _do():
            self.buffers.append(tensor)  # append before callback is called
            self.io.write_tensor(
                tensor, self.offset, partial(AsyncFileWriter.gc_callback, self.buffers, len(self.buffers) - 1), pinned
            )
            self.offset += tensor.numel() * tensor.element_size()
        if ctx is not None:
            with ctx:
                _do()
        else:
            _do()

    def register_h2d(self, num_tensors: int) -> None:
        self.io.register_h2d(num_tensors)

    def sync_before_step(self):
        self.io.sync_h2d()

    @staticmethod
    def gc_callback(listt: List, idx: int) -> None:
        listt[idx] = None

    def flush(self) -> None:
        pass

    def synchronize(self) -> None:
        self.io.synchronize()
        self.buffers.clear()

    def __del__(self) -> None:
        self.synchronize()
        os.close(self.fd)

    def register_tasks(self, num_tasks: int) -> None:
        self.io.register_tasks(num_tasks)
