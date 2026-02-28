import torch


def zeropower_newton_schulz(mat, steps: int = 5, eps: float = 1e-7):
    transposed = False
    x = mat.float()
    if x.shape[0] > x.shape[1]:
        x = x.t()
        transposed = True
    x = x / (x.norm() + eps)
    ident = torch.eye(x.shape[0], device=x.device, dtype=x.dtype)
    for _ in range(steps):
        a = x @ x.t()
        x = (1.5 * ident - 0.5 * a) @ x
    if transposed:
        x = x.t()
    return x.to(mat.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.02):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)

                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)
                update = buf

                if p.ndim >= 2:
                    shape = update.shape
                    upd2d = update.view(shape[0], -1)
                    upd2d = zeropower_newton_schulz(upd2d)
                    update = upd2d.view(shape)

                if weight_decay > 0:
                    p.mul_(1.0 - lr * weight_decay)
                p.add_(update, alpha=-lr)
        return loss


def build_muon(params, lr: float, momentum: float, weight_decay: float):
    return Muon(params, lr=lr, momentum=momentum, weight_decay=weight_decay)


def build_optimizer(name: str, model, lr: float | None = None):
    if name == "muon":
        muon_lr = 0.02 if lr is None else lr
        return build_muon(
            model.parameters(), lr=muon_lr, momentum=0.95, weight_decay=0.02
        )
    if name == "adamw":
        adamw_lr = 3e-4 if lr is None else lr
        return torch.optim.AdamW(
            model.parameters(), lr=adamw_lr, betas=(0.9, 0.95), weight_decay=0.05
        )
    raise ValueError(f"Unknown optimizer: {name}")
