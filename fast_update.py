"""Optional GPU acceleration for fixed-shape replay updates."""

import torch


def make_update(agent, mode="eager"):
    """Return a replay-update callable after the agent is on its training device.

    Select this before any optimizer step. Graph results use reused device buffers;
    consume or copy the losses before the next training update.
    """
    if mode == "eager":
        return agent.update
    if mode not in {"fused", "graph"}:
        raise ValueError(f"Unknown update mode: {mode!r}")
    device = next(agent.parameters()).device
    if device.type != "cuda":
        raise ValueError(f"{mode} updates require a CUDA agent")

    optimizers = {
        name: optimizer for name, optimizer in vars(agent).items()
        if isinstance(optimizer, torch.optim.Optimizer)
    }
    if not optimizers or any(type(optimizer) is not torch.optim.Adam or optimizer.state
                             for optimizer in optimizers.values()):
        raise ValueError("Fast updates require freshly initialized Adam optimizers")

    options = {"fused": True, "capturable": mode == "graph", "foreach": None}
    for name, optimizer in optimizers.items():
        groups = [{**group, **options} for group in optimizer.param_groups]
        setattr(agent, name, torch.optim.Adam(groups, **{**optimizer.defaults, **options}))
    if mode == "fused":
        return agent.update
    return GraphUpdate(agent, device)


class GraphUpdate:
    def __init__(self, agent, device):
        self.agent = agent
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.wm_warmup = getattr(agent, "wm_warmup", None)
        self.signature = None
        self.graph = None
        self.static_batch = None
        self.losses = None
        self.eager_updates = 0

    def _select_phase(self, batch):
        wm_guidance = self.wm_warmup is not None and self.agent.updates >= self.wm_warmup
        layout = tuple((key, value.shape, value.dtype, value.device) for key, value in batch.items())
        signature = (wm_guidance, layout)
        if signature == self.signature:
            return
        if self.graph is not None:
            # Keep the previous graph's buffers alive until its last replay completes.
            torch.cuda.synchronize(self.device)
        self.signature = signature
        self.graph = None
        self.static_batch = None
        self.losses = None
        self.eager_updates = 0

    def _eager_update(self, batch):
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            losses = self.agent.update(batch)
        current.wait_stream(self.stream)
        self.eager_updates += 1
        return losses

    def _capture(self):
        graph = torch.cuda.CUDAGraph()
        updates = self.agent.updates if self.wm_warmup is not None else None
        try:
            # Default CUDA RNG offsets advance on graph replay. Evaluation and diagnostics
            # draw from separate generators outside the graph.
            with torch.cuda.graph(graph, stream=self.stream):
                self.losses = self.agent.update(self.static_batch)
        finally:
            if updates is not None:
                # Recording visits Python, while only replay runs the recorded optimizer step.
                self.agent.updates = updates
        self.graph = graph

    def __call__(self, batch):
        self._select_phase(batch)
        if self.eager_updates < 3:
            return self._eager_update(batch)

        if self.static_batch is None:
            self.static_batch = {key: torch.empty_like(value) for key, value in batch.items()}
        for key, value in batch.items():
            self.static_batch[key].copy_(value)
        if self.graph is None:
            self._capture()
        self.graph.replay()
        if self.wm_warmup is not None:
            self.agent.updates += 1
        return self.losses
