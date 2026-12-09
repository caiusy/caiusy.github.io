"""Portable reference for the P4 bicycle-only residual; CPU smoke, not a trainer."""
import torch
from torch import nn
from torch.nn import functional as F


class BicycleResidual(nn.Module):
    """Given P4 features and frozen class logits, change only one class channel."""
    def __init__(self, channels=64, width=8, mode="single", bicycle=1):
        super().__init__()
        if mode not in {"single", "moe"}:
            raise ValueError("mode must be single or moe")
        self.mode, self.width, self.bicycle = mode, width, bicycle
        self.projection = nn.Conv2d(channels, 2 * width + 1, 1)
        self.readout = nn.Conv2d(2 * width, 1, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, features, class_logits, *, fixed_half=False):
        if fixed_half and self.mode != "moe":
            raise ValueError("fixed_half is a same-weight MoE probe")
        if not 0 <= self.bicycle < class_logits.size(1):
            raise ValueError("bicycle channel absent")
        left, right, z = self.projection(features).split((self.width, self.width, 1), dim=1)
        if self.mode == "moe":
            gate = torch.full_like(z, .5) if fixed_half else z.sigmoid()
            hidden = torch.cat((F.silu(left) * gate, F.silu(right) * (1. - gate)), dim=1)
        else:
            context = .5 * F.silu(z)
            hidden = F.silu(torch.cat((left + context, right + context), dim=1))
        b = self.bicycle
        return torch.cat((class_logits[:, :b],
                          class_logits[:, b:b + 1] + self.readout(hidden),
                          class_logits[:, b + 1:]), dim=1)


def smoke():
    """Check identity at initialization, budget and class isolation without weights/data."""
    torch.manual_seed(137)
    x, logits = torch.randn(2, 64, 26, 26), torch.randn(2, 3, 26, 26)
    for mode in ("single", "moe"):
        model = BicycleResidual(mode=mode)
        assert sum(p.numel() for p in model.parameters()) == 1122
        assert sum(t.weight.numel() for t in (model.projection, model.readout)) * 26**2 == 746304
        assert torch.equal(model(x, logits), logits)
        with torch.no_grad():
            model.readout.weight.normal_(0, .1)
        output = model(x, logits)
        assert torch.equal(output[:, (0, 2)], logits[:, (0, 2)])
        assert not torch.equal(output[:, 1], logits[:, 1])
        if mode == "moe":
            assert not torch.equal(output[:, 1], model(x, logits, fixed_half=True)[:, 1])
    print("OK: identical starting logits, equal 1x1 budget, isolated bicycle channel")


if __name__ == "__main__":
    smoke()
