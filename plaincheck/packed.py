"""A flat AdamW adapter restricted to the dense plain CNN with one parameter group."""

import torch

OPTIONS = {"lr": 0.003, "weight_decay": 0.01}


def vector(tensors):
    return torch.cat([x.reshape(-1) for x in tensors])


class Packed:
    def __init__(self, net):
        self.params = tuple(net.parameters())
        if not self.params or any(
            p.dtype != torch.float32 or not p.is_contiguous() or not p.requires_grad
            for p in self.params
        ):
            raise ValueError("Expected contiguous trainable FP32 parameters")
        with torch.no_grad():
            self.flat = torch.nn.Parameter(vector(self.params))
            offset = 0
            for p in self.params:
                p.set_(self.flat[offset : offset + p.numel()].view_as(p))
                offset += p.numel()
        self.opt = torch.optim.AdamW([self.flat], **OPTIONS)

    def zero_grad(self):
        for p in self.params:
            p.grad = None
        self.flat.grad = None

    def step(self):
        # Every parameter participates exactly once in this graph. Missing gradients are errors.
        self.flat.grad = vector(p.grad for p in self.params)
        self.opt.step()


def assert_parity(net, clone, x, y, updates=20):
    """Compare parameters and both moment vectors after every synthetic warm-up step."""
    clone.load_state_dict(net.state_dict())
    native = torch.optim.AdamW(net.parameters(), **OPTIONS)
    packed = Packed(clone)
    for step in range(updates):
        sl = slice(64 * step, 64 * (step + 1))
        for module, opt in ((net, native), (clone, packed)):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(module(x[sl]), y[sl]).backward()
            opt.step()
        state = packed.opt.state[packed.flat]
        for name in ("weights", "exp_avg", "exp_avg_sq"):
            a = vector(
                p.detach() if name == "weights" else native.state[p][name] for p in net.parameters()
            )
            b = packed.flat.detach() if name == "weights" else state[name]
            # Compare bytes, including the sign of zero.
            if a.cpu().numpy().tobytes() != b.cpu().numpy().tobytes():
                raise ValueError(f"Packed AdamW mismatch at step {step + 1}, {name}")
