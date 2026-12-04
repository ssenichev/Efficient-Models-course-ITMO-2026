"""A bidirectional single-layer LSTM as a rolled `scan`, for torch.export.

nn.LSTM exports with its sequence length pinned, because to_edge unrolls the
recurrence; Kokoro's six LSTMs would then need a method per length, and the
XNNPACK partitioner is superlinear in the unrolled graph (minutes per length).
A scan keeps one copy of the step in the graph and the length dynamic.

The input projection runs for all timesteps at once, outside the loop, as one
matmul (where nearly all of the arithmetic is); only the recurrent part,
h @ W_hh, is inside the scan. Gate order i, f, g, o, as nn.LSTM.
"""

import torch
from torch import nn
from torch._higher_order_ops.scan import scan


def _both(x_proj, w_hh_t, h0, c0):
    """Both directions in one scan. x_proj: [T, 2, 4H], the backward half
    already reversed in time; w_hh_t: [2, H, 4H], pre-transposed so the step
    has no transpose in it (one inside it copied the whole recurrent matrix
    every step); h0, c0: [2, 1, H]."""
    def step(carry, xp):
        h, c = carry
        gates = xp[:, None, :] + torch.bmm(h, w_hh_t)          # [2, 1, 4H]
        i, f, g, o = gates.chunk(4, dim=-1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return (h, c), h[:, 0, :].clone()

    _, hs = scan(step, (h0, c0), x_proj, dim=0)
    return hs                                                  # [T, 2, H]


class RolledBiLSTM(nn.Module):
    """Drop-in for nn.LSTM(..., num_layers=1, bidirectional=True, batch_first=True)
    at batch size 1. Returns (output, None).

    The loop body runs on ExecuTorch's portable kernels -- XNNPACK does not
    partition inside a scan -- so the step is kept small: both directions
    share one scan, halving the iterations, and the recurrent weights are
    stored transposed."""

    def __init__(self, lstm: nn.LSTM):
        super().__init__()
        assert lstm.num_layers == 1 and lstm.bidirectional and lstm.batch_first
        self.hidden = lstm.hidden_size
        # Kept as Linear for the input projections, so int8/GPTQ can see them.
        self.ih_f = nn.Linear(lstm.input_size, 4 * self.hidden)
        self.ih_b = nn.Linear(lstm.input_size, 4 * self.hidden)
        with torch.no_grad():
            self.ih_f.weight.copy_(lstm.weight_ih_l0)
            self.ih_f.bias.copy_(lstm.bias_ih_l0 + lstm.bias_hh_l0)
            self.ih_b.weight.copy_(lstm.weight_ih_l0_reverse)
            self.ih_b.bias.copy_(lstm.bias_ih_l0_reverse + lstm.bias_hh_l0_reverse)
        self.register_buffer("w_hh_t", torch.stack(
            [lstm.weight_hh_l0.detach().t(), lstm.weight_hh_l0_reverse.detach().t()]
        ).contiguous())                                         # [2, H, 4H]

    def forward(self, x):
        x = x[0]                                                # [T, in]
        xp = torch.stack([self.ih_f(x), self.ih_b(x).flip(0)], dim=1)   # [T, 2, 4H]
        # Separate zero states: scan refuses aliased inputs.
        h0 = x.new_zeros(2, 1, self.hidden)
        c0 = x.new_zeros(2, 1, self.hidden)
        hs = _both(xp, self.w_hh_t, h0, c0)
        return torch.cat([hs[:, 0], hs[:, 1].flip(0)], dim=-1)[None], None
