"""Calibrated behavioral SiLU models, not a transistor-level hardware simulator."""
import math
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F


class AnalogSiLU(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.index = index
        self.mode = cfg.get('activation_mode', 'ideal')
        self.segments = cfg.get('activation_segments', 16)
        self.noise = cfg.get('activation_noise', .01)
        self.gain = cfg.get('activation_gain_std', .0)
        self.offset = cfg.get('activation_offset_std', .0)
        self.output_bound = cfg.get('activation_output_bound', 8.)
        for name, value in [('input_scale', 1.), ('output_scale', 1.), ('calibrated', 0.),
                            ('gain_in', 0.), ('gain_out', 0.), ('offset_in', 0.), ('offset_out', 0.)]:
            self.register_buffer(name, torch.tensor(value))
        self.generator = None
        self.stats = None

    def sample_device(self, seed):
        # Independent per-layer streams; static scalar = one shared activation circuit per layer.
        g = torch.Generator(device=self.input_scale.device).manual_seed(seed + 104729 * (self.index + 1))
        with torch.no_grad():
            for name, std in [('gain_in', self.gain), ('gain_out', self.gain),
                              ('offset_in', self.offset), ('offset_out', self.offset)]:
                getattr(self, name).copy_(torch.randn((), device=self.input_scale.device, generator=g) * std)
        self.generator = torch.Generator(device=self.input_scale.device).manual_seed(seed + 1000003 * (self.index + 1))

    def forward(self, x):
        if self.mode == 'ideal':
            return F.silu(x)
        # FP32 device proxy even under BF16 autocast; cast back at module boundary.
        z = x.float()
        scale, rms = self.input_scale, self.output_scale
        if self.mode == 'noise_only':
            y = F.silu(z)
            if self.noise:
                y = y + self.noise * rms * torch.randn(z.shape, device=z.device, generator=self.generator)
        else:
            v = (z / scale).clamp(-1, 1)
            if self.mode == 'analog_full':
                v = (1 + self.gain_in) * v + self.offset_in
            # Uniform voltage-domain knots; curve = SiLU(s*v)/t. No extra ADC/DAC.
            v = v.clamp(-1, 1)
            position = (v + 1) * (self.segments / 2)
            left = position.floor().clamp(0, self.segments - 1)
            fraction = position - left
            x0 = (2 * left / self.segments - 1) * scale
            x1 = (2 * (left + 1) / self.segments - 1) * scale
            q = (F.silu(x0) + fraction * (F.silu(x1) - F.silu(x0))) / rms
            if self.mode == 'analog_full':
                q = (1 + self.gain_out) * q + self.offset_out
                if self.noise:
                    q = q + self.noise * torch.randn(z.shape, device=z.device, generator=self.generator)
            y = rms * q.clamp(-self.output_bound, self.output_bound)
        if self.stats is not None:
            with torch.no_grad():
                self.stats['count'] += z.numel()
                self.stats['input_saturated'] += (z.abs() > scale).sum().item()
                self.stats['error_squared'] += (y - F.silu(z)).square().sum().item()
                self.stats['output_at_bound'] += (y.abs() >= rms * self.output_bound).sum().item()
        return y.to(x.dtype)


def modules(model):
    return [m for m in model.modules() if isinstance(m, AnalogSiLU)]


def select_layers(spec, count):
    if spec == 'all': return set(range(count))
    if spec in ('front', 'middle', 'back'):
        third = ('front', 'middle', 'back').index(spec)
        return set(range(count * third // 3, count * (third + 1) // 3))
    if spec.startswith('first:'):
        n = int(spec.split(':')[1])
        if not 1 <= n <= count: raise ValueError('first:N outside layer count')
        return set(range(n))
    chosen = {int(x) for x in spec.split(',')}
    if not chosen or min(chosen) < 0 or max(chosen) >= count:
        raise ValueError('Activation layer index outside model')
    return chosen


def install(model, cfg):
    # Old checkpoints have no activation modules/buffers and remain load-compatible.
    if 'activation_mode' not in cfg: return
    chosen = select_layers(cfg.get('activation_layers', 'all'), len(model.model.layers))
    for i, layer in enumerate(model.model.layers):
        if i in chosen:
            act = AnalogSiLU(cfg, i).to(device=layer.mlp.gate_proj.weight.device)
            act.train(layer.training)
            layer.mlp.act_fn = act


@torch.no_grad()
def calibrate(student, teacher, tokens, device, batches, range_rms=6.):
    """Fixed scales from clean teacher TRAIN activations; same before/after FT."""
    acts = modules(student)
    if not acts: return
    stats = {a.index: [0., 0., 0] for a in acts}
    hooks = []
    def capture(index):
        def hook(module, inputs, output):
            x, y = inputs[0].float(), output.float()
            s = stats[index]
            s[0] += x.square().sum().item()
            s[1] += y.square().sum().item()
            s[2] += x.numel()
        return hook
    for a in acts:
        hooks.append(teacher.model.layers[a.index].mlp.act_fn.register_forward_hook(capture(a.index)))
    was_training = teacher.training
    try:
        teacher.eval()
        from smollm_analog import amp
        for row in tokens[:batches]:
            with amp(device): teacher(row[None].to(device=device, dtype=torch.long))
        for a in acts:
            sx, sy, count = stats[a.index]
            a.input_scale.fill_(max(range_rms * math.sqrt(sx / count), 1e-6))
            a.output_scale.fill_(max(math.sqrt(sy / count), 1e-6))
            a.calibrated.fill_(1)
    finally:
        for hook in hooks: hook.remove()
        teacher.train(was_training)


def sample_devices(model, seed):
    for a in modules(model): a.sample_device(seed)


@contextmanager
def evaluation_device(model, seed):
    acts = modules(model)
    saved = [(a, {k:v.clone() for k,v in a.named_buffers()}, a.generator, a.stats) for a in acts]
    try:
        for a in acts:
            a.sample_device(seed)
            a.stats = dict(count=0, input_saturated=0, error_squared=0., output_at_bound=0)
        yield
    finally:
        for a, state, generator, stats in saved:
            for k,v in state.items(): getattr(a,k).copy_(v)
            a.generator, a.stats = generator, stats


def diagnostic_stats(model):
    result = {}
    for a in modules(model):
        s = a.stats
        if s and s['count']:
            n = s['count']
            result[str(a.index)] = dict(input_scale=a.input_scale.item(), output_rms=a.output_scale.item(),
                input_saturation_fraction=s['input_saturated']/n,
                output_bound_fraction=s['output_at_bound']/n, error_rms=math.sqrt(s['error_squared']/n))
    return result
