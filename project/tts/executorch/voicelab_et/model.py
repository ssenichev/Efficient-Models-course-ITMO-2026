"""Kokoro-82M as two exportable methods.

    predict(input_ids [1,N] i64, ref_s [1,256], speed [1])
        -> d [1,N,640], t_en [1,512,N], duration [N] i64
    vocode(d, t_en, aln [1,N,F], ref_s, rand_ini [1,9], sine_noise [1,9,600F])
        -> waveform [600F] at 24 kHz

The split is forced: upstream builds the alignment with repeat_interleave over
the predicted durations, so the vocoder's input size is the predictor's
output, which no single graph can express. The host builds `aln`:
aln[n, f] = 1 where frame f belongs to phoneme n (cumulative durations).

What differs from upstream's KModel.forward_with_tokens, and why:

  - LSTMs are RolledBiLSTM (rolled_lstm.py), so both axes stay dynamic.
  - No pack_padded_sequence: at batch size 1 with no padding it is the
    identity, and it does not export. Masks are likewise all-false and dropped.
  - The vocoder's randomness is INPUT, not drawn inside: the initial harmonic
    phases (`rand_ini`, uniform, the fundamental's forced to 0) and the
    additive Gaussian (`sine_noise`, standard normal; scaled inside exactly as
    upstream). Any standard-normal source serves a runtime. To reproduce
    upstream exactly, draw torch.rand(1, 9), then
    torch.empty_strided((1, 600F, 9), (5400F, 1, 600F)).normal_().transpose(1, 2):
    upstream's randn_like runs on a transposed (non-contiguous) tensor, and
    CPU normal_ uses a different, per-element algorithm for those than for a
    contiguous one -- same seed, different numbers. Hence harmonics-first
    here. A seeded run is then
    reproducible against upstream; and two programs (fp32, int8) can be fed
    identical noise and compared sample for sample. Upstream also draws a
    third tensor (the source module's noise) that it never uses.
  - CustomSTFT (Kokoro's disable_complex path) with its boolean-mask phase
    fix-up written as torch.where, which exports; the value is identical.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .rolled_lstm import RolledBiLSTM

SAMPLES_PER_FRAME = 600        # 2x F0 upsampling, then 300x (10 * 6 * hop 5)


def roll_lstms(model: nn.Module) -> int:
    n = 0
    for name, child in list(model.named_children()):
        if isinstance(child, nn.LSTM):
            setattr(model, name, RolledBiLSTM(child))
            n += 1
        else:
            n += roll_lstms(child)
    return n


class TanhGelu(nn.Module):
    """transformers' NewGELUActivation (ALBERT's gelu_new) with x*x*x for
    pow(x, 3.0): the same value, but pow runs on ExecuTorch's portable kernel
    (39 ms of a 122 ms predict, profiled) and multiplies are delegated."""

    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) *
                                           (x + 0.044715 * (x * x * x))))


class InstanceNorm(nn.Module):
    """nn.InstanceNorm1d (affine, no running stats) written out: mean and
    variance over time. Exported as-is it is native_batch_norm_legit.no_stats
    on the portable kernel, 108 ms of a 587 ms vocode (profiled), 70 times."""

    def __init__(self, norm: nn.InstanceNorm1d):
        super().__init__()
        assert norm.affine and not norm.track_running_stats
        self.eps = norm.eps
        self.weight = nn.Parameter(norm.weight.detach().clone()[:, None])
        self.bias = nn.Parameter(norm.bias.detach().clone()[:, None])

    @staticmethod
    def _mean_t(x):
        # Over time, as a 4-D mean over (H=1, W=T): XNNPACK delegates a mean
        # over the last two axes of a 4-D tensor and not over the last axis of
        # a 3-D one, which ran portable (74 ms of a 461 ms vocode, profiled).
        # .view, not unsqueeze/indexing: ExecuTorch turns view_copy into a free
        # alias, while unsqueeze_copy/select_copy copy the tensor (53 ms when
        # tried, worse than the portable mean they replaced).
        c, t = x.shape[1], x.shape[2]
        return x.view(1, c, 1, t).mean(dim=(-2, -1), keepdim=True).view(1, c, 1)

    def forward(self, x):                                  # [1, C, T]
        c = x - self._mean_t(x)
        var = self._mean_t(c * c)
        return c * torch.rsqrt(var + self.eps) * self.weight + self.bias


def _adain_forward(self, x, s):
    # kokoro AdaIN1d.forward. `gamma + 1.0`, not `1 + gamma`: an int literal
    # exports as an int scalar tensor plus a run-time cast to float, two
    # portable ops per call; a float one folds into a constant.
    # Static slices instead of chunk, which ran as a portable split, 70 times.
    h = self.fc(s)[:, :, None]
    c = h.shape[1] // 2
    return (h[:, :c] + 1.0) * self.norm(x) + h[:, c:]


def _adalayernorm_forward(self, x, s):
    # kokoro AdaLayerNorm.forward, float literal and static slices as above
    x = x.transpose(-1, -2).transpose(1, -1)
    h = self.fc(s)[:, :, None]
    gamma, beta = h[:, :self.channels].transpose(1, -1), h[:, self.channels:].transpose(1, -1)
    x = F.layer_norm(x, (self.channels,), eps=self.eps)
    return ((gamma + 1.0) * x + beta).transpose(1, -1).transpose(-1, -2)


def _snake_resblock_forward(self, x, s):
    # kokoro AdaINResBlock1.forward. Snake's 1/alpha is a stored buffer, not
    # a reciprocal per call (48 portable ops), and sin(.)**2 is a multiply.
    for c1, c2, n1, n2, a1, a2, i1, i2 in zip(self.convs1, self.convs2, self.adain1,
                                               self.adain2, self.alpha1, self.alpha2,
                                               self.inv_alpha1, self.inv_alpha2):
        xt = n1(x, s)
        t = torch.sin(a1 * xt)
        xt = c1(xt + i1 * (t * t))
        xt = n2(xt, s)
        t = torch.sin(a2 * xt)
        xt = c2(xt + i2 * (t * t))
        x = xt + x
    return x


def _adainresblk_forward(self, x, s):
    # kokoro AdainResBlk1d.forward: 1/sqrt(2) as a float, not
    # torch.rsqrt(torch.tensor(2)) built on every call
    return (self._residual(x, s) + self._shortcut(x)) * (1.0 / math.sqrt(2.0))


def fast_ops(model: nn.Module) -> dict:
    """Swap modules that profiled as slow portable kernels, or that feed
    XNNPACK run-time scalars, for equivalent ones. Same arithmetic; see each."""
    import types
    n = {"gelu": 0, "instance_norm": 0, "adain": 0, "snake": 0}
    for m in model.modules():
        for name, child in list(m.named_children()):
            if type(child).__name__ == "NewGELUActivation":
                setattr(m, name, TanhGelu()); n["gelu"] += 1
            elif isinstance(child, nn.InstanceNorm1d):
                setattr(m, name, InstanceNorm(child)); n["instance_norm"] += 1
    for m in model.modules():
        kind = type(m).__name__
        if kind == "AdaIN1d":
            m.forward = types.MethodType(_adain_forward, m); n["adain"] += 1
        elif kind == "AdaLayerNorm":
            m.forward = types.MethodType(_adalayernorm_forward, m); n["adain"] += 1
        elif kind == "AdaINResBlock1":
            m.inv_alpha1 = [nn.Parameter(1.0 / a.detach(), requires_grad=False) for a in m.alpha1]
            m.inv_alpha2 = [nn.Parameter(1.0 / a.detach(), requires_grad=False) for a in m.alpha2]
            for k, p in enumerate(m.inv_alpha1 + m.inv_alpha2):
                m.register_parameter(f"inv_alpha_{k}", p)
            m.forward = types.MethodType(_snake_resblock_forward, m); n["snake"] += 1
        elif kind == "AdainResBlk1d":
            m.forward = types.MethodType(_adainresblk_forward, m)
    return n


def _text_encoder(te, input_ids):
    # kokoro.modules.TextEncoder.forward, no masks or packing
    x = te.embedding(input_ids).transpose(1, 2)        # [1, C, N]
    for c in te.cnn:
        x = c(x)
    x, _ = te.lstm(x.transpose(1, 2))
    return x.transpose(-1, -2)                         # [1, C, N]


def _duration_encoder(de, x, style):
    # kokoro.modules.DurationEncoder.forward, no masks or packing
    # x: [1, 512, N] (d_en), style: [1, 128]
    n = x.shape[-1]
    s = style[:, None, :].expand(1, n, style.shape[-1])  # [1, N, 128]
    x = torch.cat([x.transpose(1, 2), s], dim=-1)        # [1, N, 640]
    for block in de.lstms:
        if isinstance(block, RolledBiLSTM):
            x, _ = block(x)                                # [1, N, 512]
        else:                                              # AdaLayerNorm
            x = block(x, style)
            x = torch.cat([x, s], dim=-1)                  # [1, N, 640]
    return x


class Predict(nn.Module):
    def __init__(self, km):
        super().__init__()
        self.km = km

    def forward(self, input_ids, ref_s, speed):
        km = self.km
        # No attention mask: one unpadded utterance has nothing to mask, and
        # transformers' handling of an all-ones mask exports as a bool index
        # that PT2E's prepare breaks ("tensors used as indices must be long").
        bert = km.bert(input_ids)
        d_en = km.bert_encoder(bert).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = _duration_encoder(km.predictor.text_encoder, d_en, s)
        x, _ = km.predictor.lstm(d)
        duration = torch.sigmoid(km.predictor.duration_proj(x)).sum(dim=-1) / speed
        pred_dur = torch.round(duration).clamp(min=1).long().reshape(-1)
        t_en = _text_encoder(km.text_encoder, input_ids)
        # Contiguous on purpose. ExecuTorch records each input's memory layout
        # in the program, and t_en is built by a transpose: traced that way,
        # vocode read every contiguous t_en as transposed memory and its audio
        # was noise (correlation 0.08 with eager) while every shape was right.
        return d.contiguous(), t_en.contiguous(), pred_dur


def _sine_source(gen, f0, rand_ini, sine_noise):
    # SourceModuleHnNSF + SineGen, with the two draws passed in
    sg = gen.m_source.l_sin_gen
    harm = torch.arange(1, sg.harmonic_num + 2, dtype=f0.dtype, device=f0.device)
    fn = f0 * harm                                         # [1, T, 9]
    rad = (fn / sg.sampling_rate) % 1
    ini = rand_ini * (harm != 1).to(rand_ini.dtype)        # fundamental: no phase noise
    # upstream: rad[:, 0, :] += rand_ini, written as a mask over time rather
    # than slice-and-concatenate, which keeps it to two delegated ops. Same
    # values.
    first = (torch.arange(rad.shape[1], device=rad.device) == 0).to(rad.dtype)
    rad = rad + first[None, :, None] * ini[:, None, :]
    # Upstream resamples by scale_factor=1/300 and back by 300. Given as sizes
    # instead -- the sample count is exactly 300 x the F0 frames -- because a
    # fractional scale on a dynamic length exports as float guards torch.export
    # cannot prove. Same resampling: PyTorch derives the scale from the sizes.
    t = rad.shape[1]
    rad = F.interpolate(rad.transpose(1, 2), size=t // sg.upsample_scale,
                        mode="linear").transpose(1, 2)
    phase = torch.cumsum(rad, dim=1) * 2 * math.pi
    phase = F.interpolate(phase.transpose(1, 2) * sg.upsample_scale,
                          size=t, mode="linear").transpose(1, 2)
    sines = torch.sin(phase) * sg.sine_amp
    uv = (f0 > sg.voiced_threshold).to(f0.dtype)
    # upstream: uv * noise_std + (1 - uv) * sine_amp / 3; the same value with
    # float constants only (see _adain_forward on int literals)
    unvoiced = sg.sine_amp / 3
    noise_amp = unvoiced + uv * (sg.noise_std - unvoiced)
    sines = sines * uv + noise_amp * sine_noise.transpose(1, 2)
    return gen.m_source.l_tanh(gen.m_source.l_linear(sines))


def _stft_transform(stft, x):
    # kokoro.custom_stft.CustomSTFT.transform, phase fix-up as torch.where
    if stft.center:
        p = stft.n_fft // 2
        x = F.pad(x, (p, p), mode=stft.pad_mode)
    x = x.unsqueeze(1)
    re = F.conv1d(x, stft.weight_forward_real, stride=stft.hop_length)
    im = F.conv1d(x, stft.weight_forward_imag, stride=stft.hop_length)
    mag = torch.sqrt(re ** 2 + im ** 2 + 1e-14)
    phase = torch.atan2(im, re)
    phase = torch.where((im == 0) & (re < 0), torch.full_like(phase, math.pi), phase)
    return mag, phase


def _generator(gen, x, s, f0_curve, rand_ini, sine_noise):
    # kokoro.istftnet.Generator.forward with the source computed above
    f0 = gen.f0_upsamp(f0_curve[:, None]).transpose(1, 2)          # [1, T, 1]
    har_source = _sine_source(gen, f0, rand_ini, sine_noise).transpose(1, 2).squeeze(1)
    har_spec, har_phase = _stft_transform(gen.stft, har_source)
    har = torch.cat([har_spec, har_phase], dim=1)
    for i in range(gen.num_upsamples):
        x = F.leaky_relu(x, negative_slope=0.1)
        x_source = gen.noise_res[i](gen.noise_convs[i](har), s)
        x = gen.ups[i](x)
        if i == gen.num_upsamples - 1:
            x = gen.reflection_pad(x)
        x = x + x_source
        xs = None
        for j in range(gen.num_kernels):
            r = gen.resblocks[i * gen.num_kernels + j](x, s)
            xs = r if xs is None else xs + r
        x = xs / gen.num_kernels
    x = gen.conv_post(F.leaky_relu(x))
    spec = torch.exp(x[:, :gen.post_n_fft // 2 + 1, :])
    phase = torch.sin(x[:, gen.post_n_fft // 2 + 1:, :])
    return gen.stft.inverse(spec, phase)


class Vocode(nn.Module):
    def __init__(self, km):
        super().__init__()
        self.km = km

    def forward(self, d, t_en, aln, ref_s, rand_ini, sine_noise):
        km = self.km
        s = ref_s[:, 128:]
        en = d.transpose(-1, -2) @ aln
        f0_pred, n_pred = km.predictor.F0Ntrain(en, s)
        asr = t_en @ aln
        dec = km.decoder
        # kokoro.istftnet.Decoder.forward, up to the generator
        f0 = dec.F0_conv(f0_pred.unsqueeze(1))
        n = dec.N_conv(n_pred.unsqueeze(1))
        x = dec.encode(torch.cat([asr, f0, n], dim=1), ref_s[:, :128])
        asr_res = dec.asr_res(asr)
        res = True
        for block in dec.decode:
            if res:
                x = torch.cat([x, asr_res, f0, n], dim=1)
            x = block(x, ref_s[:, :128])
            if block.upsample_type != "none":
                res = False
        return _generator(dec.generator, x, ref_s[:, :128], f0_pred, rand_ini,
                          sine_noise).reshape(-1)


def alignment(duration: torch.Tensor) -> torch.Tensor:
    """[N] durations -> [1, N, sum] 0/1 alignment, as the host must build it."""
    ends = torch.cumsum(duration, 0)
    starts = ends - duration
    frame = torch.arange(int(ends[-1]))
    return ((frame[None, :] >= starts[:, None]) & (frame[None, :] < ends[:, None])).float()[None]


def load(asset_dir):
    from kokoro import KModel
    km = KModel(repo_id="hexgrad/Kokoro-82M", config=f"{asset_dir}/config.json",
                model=f"{asset_dir}/kokoro-v1_0.pth", disable_complex=True).eval()
    return km
