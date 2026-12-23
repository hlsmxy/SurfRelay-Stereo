"""Batch-one CPU RGB8 to owned CPU FP32 staging used in Table IV."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


class AlignedPredictor:
    """Keep one shape's pinned input buffers and graph alive for serial requests."""

    def __init__(self, forward, *, graph):
        self.forward = forward
        self.use_graph = graph
        self.shape = None
        self.stager = ThreadPoolExecutor(max_workers=1)

    def _compute(self):
        with torch.autocast("cuda", cache_enabled=False):
            pred = self.forward(self.gpu, self.host[1])
            return pred, torch.isfinite(pred).all()

    def _setup(self, left, right):
        self.shape = None
        self.graph = self.outputs = None
        self.host = torch.empty((2, *left.shape), dtype=torch.uint8, pin_memory=True)
        self.views = self.host.numpy()
        self.views[0], self.views[1] = left, right
        self.gpu = self.host.cuda()
        self.valid = torch.empty((), dtype=torch.bool, pin_memory=True)
        if self.use_graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._compute()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.outputs = self._compute()
            torch.cuda.synchronize()
        self.shape = left.shape

    @torch.inference_mode()
    def __call__(self, left, right):
        if left.shape != self.shape:
            self._setup(left, right)
        copy_right = self.stager.submit(np.copyto, self.views[1], right)
        np.copyto(self.views[0], left)
        self.gpu[0].copy_(self.host[0], non_blocking=True)
        copy_right.result()
        if self.use_graph:
            self.graph.replay()
            output, valid = self.outputs
        else:
            output, valid = self._compute()
        self.valid.copy_(valid, non_blocking=True)
        # Never return a view of graph storage or reuse a live caller's output.
        result = torch.empty(output.shape, dtype=torch.float32, pin_memory=True)
        result.copy_(output, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        if not self.valid.item():
            raise ValueError("Non-finite disparity")
        return result.numpy()
