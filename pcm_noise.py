"""PCM noise adapted from IBM/analog-foundation-models/apply_noise_model.py.

Copyright (c) 2025 International Business Machines. MIT license; see
THIRD_PARTY_LICENSES.txt. Adaptations: explicit generator, no in-place input
mutation, device-safe coefficients, and preserve caller's dtype.
The upstream polynomial's FP16 rounding is retained. Numerical evaluation
uses the input dtype, so FP32 master weights differ from FP16 deployment.
"""
import torch

OD = (2.939751381126213e-05, -0.00371581208142707,
      0.22419685954327148, 2.5797410660159494)
TD = (1.2329755395573392e-05, -0.003054993405157235,
      0.2453487119885723, 2.110295720240385)


def noise_std(conductance, coefficients):
    result = torch.zeros_like(conductance)
    for coefficient in coefficients:
        result = result * conductance + coefficient
    result = result.to(torch.float16)
    if not torch.isfinite(result).all():
        raise FloatingPointError("PCM polynomial produced non-finite noise scale")
    return result


@torch.no_grad()
def pcm_weights(weights, generator, max_input_size=-1):
    if weights.ndim != 2:
        raise ValueError("PCM noise expects an [out, in] weight matrix")
    width = weights.shape[1]
    count = math_ceil_div(width, max_input_size) if max_input_size > 0 else 1
    base, extra = divmod(width, count)
    tiles = torch.split(weights, [base + (i < extra) for i in range(count)], dim=1)
    scales = [1 / (tile.abs().amax(dim=1, keepdim=True) + torch.finfo(torch.float16).tiny)
              for tile in tiles]
    scale = torch.cat([s.expand_as(t) for s, t in zip(scales, tiles)], dim=1)
    conductance = weights * scale * 180
    magnitude = conductance.abs()
    od = conductance + torch.randn(weights.shape, device=weights.device, dtype=weights.dtype,
                                   generator=generator) * noise_std(magnitude, OD)
    od[magnitude < 0.6] = 0
    td = conductance + torch.randn(weights.shape, device=weights.device, dtype=weights.dtype,
                                   generator=generator) * noise_std(magnitude, TD)
    return torch.where(magnitude > 52.5, td, od) / 180 / scale


def math_ceil_div(a, b):
    return (a + b - 1) // b
