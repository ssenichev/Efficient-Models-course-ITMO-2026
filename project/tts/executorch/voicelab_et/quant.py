"""Dynamic W8A8 RTN quantization; adapted from the attributed Kokoro exporter.

No GPTQ or calibration-data dependency. Dynamic activations are quantized per call.
Style projections and recurrent loop kernels remain FP32.
"""
import torch
from torch import nn

def remove_weight_norm(model: nn.Module) -> int:
    """Bake weight_norm's g * v / ||v|| into a plain weight. The quantizer only
    sees a weight that is a constant; under weight_norm it is recomputed on
    every call. Exact: the baked weight is what the hook would compute."""
    n = 0
    for m in model.modules():
        if hasattr(m, "weight_g") and hasattr(m, "weight_v"):
            torch.nn.utils.remove_weight_norm(m)
            n += 1
    return n


class KeepFloat(nn.Linear):
    """A linear the quantizer must leave fp32 (see keep_style_float)."""


def keep_style_float(model: nn.Module) -> int:
    """The style projections stay fp32.

    Each of the 73 AdaIN1d / AdaLayerNorm layers projects the SAME style
    vector, so dynamic quantization puts one shared choose_qparams in front of
    every one of them, and XNNPACK can fuse that into none: partitioning fails
    with "Invalid partition, found dependency cycles" (Supertonic's style
    attention, again). They are 6.4 M of 78.7 M parameters, and each runs once
    per utterance on a 128-vector, so fp32 costs size and no time."""
    n = 0
    for m in model.modules():
        if type(m).__name__ in ("AdaIN1d", "AdaLayerNorm"):
            old = m.fc
            new = KeepFloat(old.in_features, old.out_features, bias=old.bias is not None)
            new.load_state_dict(old.state_dict())
            m.fc = new
            n += 1
    return n


def quantizable(model: nn.Module, prefix=""):
    """Every layer GPTQ and qd8 can take: Linear, Conv1d and ConvTranspose1d
    with groups == 1. Depthwise ones (UpSample1d's pool) stay float."""
    out = {}
    for name, m in model.named_modules():
        full = f"{prefix}{name}"
        if isinstance(m, KeepFloat):
            continue
        if isinstance(m, nn.Linear):
            out[full] = m
        elif isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)) and m.groups == 1:
            out[full] = m
    return out


class Conv1dAs2d(nn.Module):
    """Conv1d (or ConvTranspose1d) computed as the 2-D one of height 1.

    ExecuTorch 1.5.1's XNNPACK quantizer takes dynamic int8 only for 2-D
    convolutions ("Only annotate dynamically quantized conv if it's 2D"), and
    every convolution in Kokoro is 1-D -- so without this, int8 quantized 3 of
    the vocoder's layers and the file shrank 13 %. A height-1 2-D convolution
    is the same arithmetic. The weight keeps its layout with a unit dimension
    inserted, so per-channel axes (0, or 1 for transposed) are unchanged and
    GPTQ's integers survive the rewrite."""

    def __init__(self, conv):
        super().__init__()
        k, = conv.kernel_size
        s, = conv.stride
        d, = conv.dilation
        p, = conv.padding
        if isinstance(conv, nn.ConvTranspose1d):
            op, = conv.output_padding
            self.conv = nn.ConvTranspose2d(conv.in_channels, conv.out_channels, (1, k),
                                           stride=(1, s), padding=(0, p),
                                           output_padding=(0, op), dilation=(1, d),
                                           bias=conv.bias is not None)
        else:
            assert conv.padding_mode == "zeros"
            self.conv = nn.Conv2d(conv.in_channels, conv.out_channels, (1, k),
                                  stride=(1, s), padding=(0, p), dilation=(1, d),
                                  bias=conv.bias is not None)
        with torch.no_grad():
            self.conv.weight.copy_(conv.weight[:, :, None, :])
            if conv.bias is not None:
                self.conv.bias.copy_(conv.bias)

    def forward(self, x):
        # .view, not x[:, :, None, :]: ExecuTorch makes view_copy a free alias,
        # while unsqueeze_copy/select_copy copy the whole tensor each time.
        y = self.conv(x.view(x.shape[0], x.shape[1], 1, x.shape[2]))
        return y.view(y.shape[0], y.shape[1], y.shape[3])


def convs_as_2d(model: nn.Module, skip=(), prefix="") -> int:
    """Every groups==1 convolution as 2-D, except under the `skip` prefixes:
    a 1-D convolution is one the quantizer leaves fp32, which is how
    --keep-float keeps them."""
    n = 0
    for name, child in list(model.named_children()):
        full = f"{prefix}{name}"
        if any(full == k or full.startswith(k + ".") for k in skip):
            continue
        if isinstance(child, (nn.Conv1d, nn.ConvTranspose1d)) and child.groups == 1:
            setattr(model, name, Conv1dAs2d(child))
            n += 1
        else:
            n += convs_as_2d(child, skip, full + ".")
    return n


def keep_float(model: nn.Module, prefixes, prefix="") -> int:
    """Linears under `prefixes` become KeepFloat, which the quantizer skips
    (set_module_name(name, None) is refused by this ExecuTorch version)."""
    n = 0
    for name, child in list(model.named_children()):
        full = f"{prefix}{name}"
        inside = any(full == k or full.startswith(k + ".") for k in prefixes)
        if inside and type(child) is nn.Linear:
            new = KeepFloat(child.in_features, child.out_features, bias=child.bias is not None)
            new.load_state_dict(child.state_dict())
            setattr(model, name, new)
            n += 1
        else:
            n += keep_float(child, prefixes, full + ".")
    return n


def qd8(module, sample, dynamic_shapes, allow_none=False):
    """torch.export (dynamic) -> PT2E dynamic int8 on linear/conv/conv_transpose
    -> re-export. Modules named in keep_float stay fp32."""
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
        XNNPACKQuantizer, get_symmetric_quantization_config)
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    q = XNNPACKQuantizer()
    q.set_global(get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True))
    q.set_module_type(KeepFloat, None)
    print(f"PT2E {type(module).__name__}: capturing dynamic graph", flush=True)
    ep = torch.export.export(module, sample, dynamic_shapes=dynamic_shapes, strict=False)
    gm = prepare_pt2e(ep.module(), q)
    gm(*sample)
    gm = convert_pt2e(gm)
    n_q = sum(1 for nd in gm.graph.nodes
              if nd.op == "call_function" and "dequantize_per_channel" in str(nd.target))
    if n_q == 0 and not allow_none:
        raise RuntimeError("PT2E annotated nothing; quantization silently skipped")
    print(f"PT2E {type(module).__name__}: {n_q} quantized weight tensors; re-exporting", flush=True)
    return torch.export.export(gm, sample, dynamic_shapes=dynamic_shapes, strict=False), n_q
