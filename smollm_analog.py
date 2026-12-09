"""Single-GPU adaptation of Analog Foundation Models; requires official AIHWKIT.

This is a small-scale method adaptation, not reproduction of paper metrics.
See README.md for source mapping and experimental differences.
"""
import argparse
import copy
import gc
import importlib.metadata as metadata
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.optimization import get_polynomial_decay_schedule_with_warmup

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False))


def device_or_fail(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this session. Run nvidia-smi in your host terminal; no CPU fallback is performed.")
    return torch.device(name)


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def load_base(model_id, device, revision=None):
    # Float32 master weights + BF16 autocast keep small AdamW updates representable.
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32,
                                               attn_implementation="sdpa")
    model.config.use_cache = False
    return model.to(device)


def analogize(model, cfg):
    from aihwkit_lightning.nn import AnalogLinear
    from aihwkit_lightning.simulator.configs import TorchInferenceRPUConfig
    from aihwkit_lightning.simulator.parameters.enums import WeightClipType
    import aihwkit_lightning.simulator.parameters.enums as enums

    rpu = TorchInferenceRPUConfig()
    rpu.forward.inp_res = 254
    rpu.forward.out_res = 254
    rpu.forward.out_bound = 14.0
    rpu.forward.out_noise = 0.0
    rpu.mapping.max_input_size = -1
    rpu.clip.type = WeightClipType.LAYER_GAUSSIAN_PER_CHANNEL
    rpu.clip.sigma = cfg["clip_sigma"]
    rpu.modifier.std_dev = cfg["noise_std"]
    if hasattr(rpu.modifier, "noise_type"):
        rpu.modifier.noise_type = enums.WeightNoiseInjectionType.ADD_NORMAL_PER_CHANNEL
    else:
        rpu.modifier.type = enums.WeightModifierType.ADD_NORMAL_PER_CHANNEL
        rpu.modifier.enable_during_test = False
    ir = rpu.pre_post.input_range
    ir.enable = True
    ir.learn_input_range = True
    ir.init_from_data = cfg["range_init_batches"]
    ir.init_std_alpha = 18.0
    ir.init_value = 3.0
    ir.decay = 0.01
    ir.input_min_percentage = 0.95
    # Explicit layer replacement preserves the HF root and tied embedding/lm_head.
    names = []
    for name, layer in list(model.named_modules()):
        if isinstance(layer, torch.nn.Linear) and name != "lm_head":
            parent_path, _, leaf = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            converted_layer = AnalogLinear.from_digital(layer, copy.deepcopy(rpu))
            converted_layer.train(layer.training)
            setattr(parent, leaf, converted_layer)
            names.append(name)
    if not names:
        raise RuntimeError("No analog layers converted")
    if model.config.tie_word_embeddings:
        assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    from analog_silu import install
    install(model, cfg)
    return names


def analog_layers(model):
    from aihwkit_lightning.nn import AnalogLinear
    return [(n, m) for n, m in model.named_modules() if isinstance(m, AnalogLinear)]


def kd_loss(student, teacher):
    # Stable KL(teacher || student), T=1, averaged over tokens as in original repo.
    return F.kl_div(F.log_softmax(student.float(), dim=-1),
                    F.log_softmax(teacher.detach().float(), dim=-1),
                    log_target=True, reduction="sum") / student.shape[0] / student.shape[1]


@torch.no_grad()
def student_rollout(student, bos, length, device):
    """GKD-style fresh student sequences; quantization on, weight noise off.

    Eval mode freezes range calibration and training noise during cached decoding.
    Forward KL on all resulting prefixes is computed separately with gradients.
    """
    was_training = student.training
    try:
        student.eval()
        prompt = torch.tensor([[bos]], device=device, dtype=torch.long)
        with amp(device):
            return student.generate(
                prompt, generation_config=GenerationConfig(
                    do_sample=True, temperature=1.0, top_k=50, top_p=1.0,
                    max_new_tokens=length - 1, min_new_tokens=length - 1,
                    eos_token_id=None, pad_token_id=bos, bos_token_id=bos,
                    use_cache=True))
    finally:
        student.train(was_training)


def make_scheduler(optimizer, steps, warmup_ratio, lr_end):
    # Matches the repository's polynomial scheduler and HF default power=1.
    return get_polynomial_decay_schedule_with_warmup(
        optimizer, num_warmup_steps=math.ceil(steps * warmup_ratio),
        num_training_steps=steps, lr_end=lr_end, power=1.0)


@torch.no_grad()
def calibrate_for_baseline(model, train_tokens, device, batches):
    """Calibrate only activation ranges using training data; never update weights.

    Preserve training noise settings and RNG state. The temporary noise-free
    forwards avoid conflating poor initial ranges with the weight-noise effect.
    """
    layers = analog_layers(model)
    modifiers = [(m, m.rpu_config.modifier.std_dev,
                  m.rpu_config.pre_post.input_range.init_from_data) for _, m in layers]
    was_training = model.training
    from analog_silu import modules as activation_modules
    activation_modes = [(a, a.mode) for a in activation_modules(model)]
    try:
        # Range initialization is deterministic; activation errors are enabled afterward.
        for a, _ in activation_modes: a.mode = "ideal"
        for layer, _, _ in modifiers:
            layer.rpu_config.modifier.std_dev = 0.0
            layer.rpu_config.pre_post.input_range.init_from_data = batches
        model.train()
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            for index in range(batches):
                x = train_tokens[index % len(train_tokens)].unsqueeze(0).to(device=device, dtype=torch.long)
                with amp(device):
                    model(x)
    finally:
        for layer, noise, init_batches in modifiers:
            layer.rpu_config.modifier.std_dev = noise
            layer.rpu_config.pre_post.input_range.init_from_data = init_batches
        for a, mode in activation_modes: a.mode = mode
        model.train(was_training)


def baseline_student(model, ds, device, cfg):
    calibrate_for_baseline(model, ds["train"], device, cfg["baseline_calibration_batches"])
    return evaluate_noise(model, ds["eval"], device, cfg["eval_sigmas"], cfg["eval_seeds"],
                          cfg["eval_noise"], cfg["pcm_tile_size"])


def generate(args):
    device = device_or_fail(args.device)
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite dataset: {out}")
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_base(args.model, device).eval()
    # Generation needs no FP32 master weights; training still keeps them.
    if device.type == "cuda":
        model.to(dtype=torch.bfloat16)
    model.config.use_cache = True
    if args.seq_len > model.config.max_position_embeddings:
        raise ValueError("Sequence length exceeds model context")
    bos = tokenizer.bos_token_id
    if bos is None:
        raise ValueError("Tokenizer has no BOS token; choose an explicit start policy")
    generation = GenerationConfig(do_sample=True, top_k=50, top_p=1.0, temperature=1.0,
                                  max_new_tokens=args.seq_len - 1,
                                  min_new_tokens=args.seq_len - 1, eos_token_id=None,
                                  pad_token_id=tokenizer.eos_token_id, bos_token_id=bos,
                                  use_cache=True)
    blocks = []
    total_blocks = args.train_blocks + args.eval_blocks
    started = time.monotonic()
    effective_batch_size = args.generation_batch_size
    completed_batch_sizes = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), amp(device):
        while len(blocks) < total_blocks:
            batch_size = min(effective_batch_size, total_blocks - len(blocks))
            cpu_rng = torch.get_rng_state()
            cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            oom = False
            try:
                inputs = torch.full((batch_size, 1), bos, device=device, dtype=torch.long)
                tokens = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                        generation_config=generation)
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise RuntimeError("Generation OOM at batch=1. Check other GPU processes and free memory.") from None
                oom = True
            if oom:
                # Leave except first so traceback-held KV tensors can be freed.
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.set_rng_state(cuda_rng, device)
                torch.set_rng_state(cpu_rng)
                effective_batch_size = max(1, batch_size // 2)
                print(json.dumps({"event": "generation_oom_retry", "failed_batch_size": batch_size,
                                  "retry_batch_size": effective_batch_size,
                                  "completed_blocks": len(blocks)}), flush=True)
                continue
            assert tokens.shape == (batch_size, args.seq_len)
            blocks.extend(tokens.cpu().to(torch.int32).unbind(0))
            del tokens, inputs
            completed_batch_sizes.append(batch_size)
            done = len(blocks)
            elapsed = time.monotonic() - started
            throughput = done * (args.seq_len - 1) / elapsed
            progress = {"generated_blocks": done, "total_blocks": total_blocks,
                        "batch_size": batch_size, "tokens_per_second": round(throughput, 1),
                        "eta_minutes": round((total_blocks - done) * (args.seq_len - 1) / throughput / 60, 1)}
            if device.type == "cuda":
                progress["peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            print(json.dumps(progress), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": torch.stack(blocks[:args.train_blocks]),
                "eval": torch.stack(blocks[args.train_blocks:]),
                "model": args.model, "seed": args.seed,
                "generation_batch_size": args.generation_batch_size,
                "completed_batch_sizes": completed_batch_sizes,
                "model_commit": getattr(model.config, "_commit_hash", None),
                "sampling": generation.to_dict()}, out)


@torch.no_grad()
def perplexity(model, tokens, device):
    model.eval()
    total, count = 0.0, 0
    for row in tokens:
        x = row.unsqueeze(0).to(device=device, dtype=torch.long)
        with amp(device):
            logits = model(x).logits
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                               x[:, 1:].reshape(-1), reduction="sum")
        total += loss.item()
        count += x.shape[1] - 1
    nll = total / count
    return {"nll": nll, "perplexity": math.exp(nll) if nll < 700 else None,
            "tokens": count}


def evaluate_noise(model, tokens, device, sigmas, seeds, noise_model="gaussian", pcm_tile_size=-1):
    # Every programming-noise realization is fixed across the entire eval split.
    if noise_model not in ("pcm", "gaussian"):
        raise ValueError("Unknown evaluation noise model")
    if noise_model == "pcm":
        from pcm_noise import pcm_weights
        sigmas = [None]  # PCM conductance-dependent noise is not a fixed percentage.
    layers = analog_layers(model)
    pristine = {n: m.weight.detach().clone() for n, m in layers}
    results = []
    try:
        for sigma in sigmas:
            for seed in seeds:
                rng = torch.Generator(device=device).manual_seed(seed)
                with torch.no_grad():
                    for name, layer in layers:
                        w = pristine[name]
                        if noise_model == "pcm":
                            noisy = pcm_weights(w, rng, pcm_tile_size)
                        else:
                            noise = torch.randn(w.shape, generator=rng, device=device, dtype=w.dtype)
                            noisy = w + sigma * w.abs().amax(dim=1, keepdim=True) * noise
                        layer.weight.copy_(noisy)
                from analog_silu import evaluation_device, diagnostic_stats
                with evaluation_device(model, seed):
                    scores = perplexity(model, tokens, device)
                    activation_stats = diagnostic_stats(model)
                results.append({"noise_model": noise_model, "sigma": sigma, "seed": seed,
                                **scores, "activation_stats": activation_stats})
    finally:
        with torch.no_grad():
            for name, layer in layers:
                layer.weight.copy_(pristine[name])
    return results


def restore(checkpoint, device, weights="analog_state.pt"):
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(checkpoint),
                                           attn_implementation="sdpa")
    cfg = json.loads((Path(checkpoint) / "run_config.json").read_text())
    analogize(model, cfg)
    model.load_state_dict(torch.load(Path(checkpoint) / weights,
                                    map_location="cpu", weights_only=True), strict=True)
    # Calibration counters are saved, and forward eval must not update ranges.
    model.config.use_cache = False
    return model.to(device).eval(), cfg


def train(args):
    os.environ.setdefault("WANDB_CACHE_DIR", str(Path(".cache/wandb").resolve()))
    Path(os.environ["WANDB_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    import wandb

    device_or_fail(args.device)
    if Path(args.output).exists():
        raise FileExistsError(f"Use a new run directory: {args.output}")
    # Fail before creating a remote run if the simulator is missing.
    import aihwkit_lightning  # noqa: F401
    config = {k: v for k, v in vars(args).items() if k != "func"}
    config.update({"data_policy": args.data_policy,
                   "rollout_policy": "quantized_student_without_weight_noise_topk50" if args.data_policy == "on-policy" else None,
                   "train_noise": "per_output_channel_gaussian_resampled_per_forward",
                   "eval_noise_protocol": args.eval_noise,
                   "input_bits": 8, "output_bits": 8, "output_noise": 0.0})
    Path(args.wandb_dir).mkdir(parents=True, exist_ok=True)
    with wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                    name=args.wandb_name or Path(args.output).name,
                    mode=args.wandb_mode, dir=args.wandb_dir, config=config) as run:
        run.define_metric("train/step")
        run.define_metric("train/*", step_metric="train/step")
        run.summary["status"] = "running"
        try:
            _train(args, run)
        except BaseException:
            run.summary["status"] = "failed"
            raise


def _train(args, run):
    device = device_or_fail(args.device)
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(f"Use a new run directory: {out}")
    ds = torch.load(args.data, map_location="cpu", weights_only=True)
    if ds["model"] != args.model:
        raise ValueError("Dataset tokenizer/model differs from requested teacher")
    if args.train_seq_len:
        ds["train"] = ds["train"][:, :args.train_seq_len]
    if args.eval_seq_len:
        ds["eval"] = ds["eval"][:, :args.eval_seq_len]
    if args.max_eval_blocks:
        ds["eval"] = ds["eval"][:args.max_eval_blocks]
    cfg = vars(args).copy()
    cfg.pop("func")
    cfg["data_source"] = ds.get("source", "teacher-generated synthetic tokens")
    cfg["loss"] = "kl"
    cfg["distillation_temperature"] = 1.0
    cfg["distillation_beta"] = 1.0
    if args.steps * args.accumulation <= args.range_init_batches:
        raise ValueError("Run must extend beyond input-range initialization; increase steps or lower --range-init-batches")
    validation_tokens = None
    if args.validation_data:
        validation_ds = torch.load(args.validation_data, map_location="cpu", weights_only=True)
        if validation_ds["model"] != args.model:
            raise ValueError("Validation model mismatch")
        validation_tokens = validation_ds["train"]
        import hashlib
        cfg["validation_sha256"] = hashlib.sha256(Path(args.validation_data).read_bytes()).hexdigest()
        if any(torch.equal(row, split_row) for row in validation_tokens
               for split in (ds["train"], ds["eval"]) for split_row in split):
            raise ValueError("Validation data overlaps train/test")
        cfg["best_selection"] = "lowest validation mean PCM NLL, seeds 100..109; trained checkpoints only"
    if args.selection_from_eval:
        if args.validation_data:
            raise ValueError("Choose either --selection-from-eval or --validation-data")
        validation_tokens = ds["eval"]
        cfg["best_selection"] = "minimum FineWeb validation mean PCM NLL, seeds 100..109; test is external"
    best_score = float("inf")
    torch.manual_seed(args.seed)
    teacher = load_base(args.model, device, ds.get("model_commit")).eval().requires_grad_(False)
    model_commit = ds.get("model_commit") or getattr(teacher.config, "_commit_hash", None)
    student = load_base(args.model, device, ds.get("model_commit"))
    converted = analogize(student, cfg)
    from analog_silu import calibrate, sample_devices
    calibrate(student, teacher, ds["train"], device, args.baseline_calibration_batches,
              args.activation_range_rms)
    input_ranges = [p for n, p in student.named_parameters() if n.endswith("input_range")]
    if not input_ranges or not all(p.requires_grad for p in input_ranges):
        raise RuntimeError("Input ranges are absent or not trainable")
    ids = {id(p) for p in input_ranges}
    optimizer = torch.optim.AdamW([
        {"params": [p for p in student.parameters() if id(p) not in ids], "weight_decay": 0.01},
        {"params": input_ranges, "weight_decay": 0.0},
    ], lr=args.lr, betas=(0.9, 0.98), eps=1e-6)
    scheduler = make_scheduler(optimizer, args.steps, args.warmup_ratio, args.lr_end)
    teacher_baseline = perplexity(teacher, ds["eval"], device)
    run.log({f"eval/teacher/{k}": v for k, v in teacher_baseline.items()})
    # Save/restore all student buffers so baseline calibration does not alter
    # the subsequent training initialization or its range warm-up schedule.
    initial_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    before_baseline = baseline_student(student, ds, device, cfg)
    student.load_state_dict(initial_state, strict=True)
    del initial_state
    if args.precalibrate_ranges:
        calibrate_for_baseline(student, ds["train"], device, args.baseline_calibration_batches)
        for _, layer in analog_layers(student):
            layer.input_range_update_idx.fill_(args.range_init_batches)
    out.mkdir(parents=True)
    cfg["model_commit"] = model_commit
    student.config.save_pretrained(out)
    write_json(out / "run_config.json", cfg)
    write_json(out / "before_training.json", {"teacher_digital": teacher_baseline,
                                               "student_before": before_baseline,
                                               "calibration_batches": args.baseline_calibration_batches})
    from tracking import log_noise_results
    log_noise_results(run, "student_before", before_baseline)
    run.config.update({"sequence_length": int(ds["train"].shape[1]),
                       "train_blocks": len(ds["train"]), "eval_blocks": len(ds["eval"]),
                       "analog_layer_count": len(converted), "analog_layer_names": converted})
    first_weight = analog_layers(student)[0][1].weight
    weight_before = first_weight.detach().clone()
    history = []
    seen_range_grad = False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.monotonic()
    order_rng = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(ds["train"]), generator=order_rng)
    cursor = 0
    student.train()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        step_lr = optimizer.param_groups[0]["lr"]
        for _ in range(args.accumulation):
            if cursor == len(order):
                order = torch.randperm(len(ds["train"]), generator=order_rng)
                cursor = 0
            x = ds["train"][order[cursor]].unsqueeze(0).to(device=device, dtype=torch.long)
            cursor += 1
            sample_devices(student, args.seed + step * args.accumulation + _ + 10000)
            if args.data_policy == "on-policy":
                x = student_rollout(student, teacher.config.bos_token_id, x.shape[1], device)
            with torch.no_grad(), amp(device):
                targets = teacher(x).logits
            with amp(device):
                predictions = student(x).logits
                loss = kd_loss(predictions, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            (loss / args.accumulation).backward()
            total_loss += loss.item() / args.accumulation
            del targets, predictions, loss
        seen_range_grad |= any(p.grad is not None and p.grad.abs().max().item() > 0 for p in input_ranges)
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for _, layer in analog_layers(student):
                if args.weight_clipping == "on":
                    layer.clip_weights()
        record = {"step": step + 1, "kl": total_loss, "grad_norm": float(norm), "lr": step_lr}
        history.append(record)
        log = {"train/step": step + 1, "train/kl": total_loss,
               "train/grad_norm": float(norm), "train/lr": step_lr,
               "train/tokens": (step + 1) * args.accumulation * x.shape[1]}
        if device.type == "cuda":
            log["train/allocated_gb"] = torch.cuda.memory_allocated() / 1e9
            log["train/peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            from checkpoints import save_checkpoint
            checkpoint_cfg = dict(cfg, model_commit=model_commit)
            checkpoint = save_checkpoint(out, step + 1, student, checkpoint_cfg, optimizer,
                                         scheduler, history, order, cursor, order_rng,
                                         args.keep_checkpoints)
            from checkpoints import save_weights_atomic, validation_score
            save_weights_atomic(student, out / "last_model.pt")
            write_json(out / "last_model.json", {"step": step + 1, "complete": step + 1 == args.steps})
            print(f"Saved intermediate checkpoint: {checkpoint}", flush=True)
        if validation_tokens is not None and ((step + 1) % (args.validation_every or args.save_every) == 0 or step + 1 == args.steps):
            from checkpoints import save_weights_atomic, validation_score
            score, validation_rows = validation_score(student, validation_tokens, device, list(range(100,110)))
            log["validation/pcm_nll"] = score
            with (out / "validation_history.jsonl").open("a") as handle:
                handle.write(json.dumps({"step":step+1,"nll":score})+"\n")
            if score < best_score:
                best_score = score
                save_weights_atomic(student, out / "best_model.pt")
                write_json(out / "best_model.json", {"step":step+1,"validation_nll":score,
                           "validation_data":args.validation_data,"rows":validation_rows})
        run.log(log)
        print(json.dumps(record), flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    trained_tokens = args.steps * args.accumulation * ds["train"].shape[1]
    if torch.equal(first_weight, weight_before):
        raise RuntimeError("Analog weights did not change")
    if not seen_range_grad:
        raise RuntimeError("No nonzero input-range gradients observed")
    cfg["model_commit"] = model_commit
    cfg["versions"] = {n: metadata.version(n) for n in ("torch", "transformers", "aihwkit-lightning")}
    write_json(out / "run_config.json", cfg)
    run.config.update({"versions": cfg["versions"], "model_commit": cfg["model_commit"]})
    write_json(out / "wandb_run.json", {"id": run.id, "url": run.url,
                                      "mode": args.wandb_mode, "dir": run.dir})
    student.config.save_pretrained(out)
    AutoTokenizer.from_pretrained(args.model, revision=model_commit).save_pretrained(out)
    # Reconstruct RPU config explicitly; strip AIHWKIT's pickled metadata.
    torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()}, out / "analog_state.pt")
    student.eval()
    probe = ds["eval"][0].unsqueeze(0).to(device=device, dtype=torch.long)
    from analog_silu import evaluation_device
    with evaluation_device(student, 0), torch.no_grad(), amp(device):
        expected = student(probe).logits.detach().cpu()
    del teacher, optimizer, scheduler
    reloaded, _ = restore(out, device)
    with evaluation_device(reloaded, 0), torch.no_grad(), amp(device):
        actual = reloaded(probe).logits.detach().cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    del reloaded, expected, actual
    report = {"kind": "small-scale-method-smoke-test", "analog_layers": len(converted),
              "input_range_gradient_observed": seen_range_grad, "reload_verified": True,
              "teacher_digital": teacher_baseline, "training": history,
              "loss_type": "kl", "kl_direction": "teacher_to_student",
              "data_policy": args.data_policy, "weight_clipping": args.weight_clipping,
              "precalibrate_ranges": args.precalibrate_ranges, "student_before": before_baseline,
              "train_tokens": trained_tokens, "train_seconds": elapsed,
              "train_tokens_per_second": trained_tokens / elapsed,
              "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
              "evaluation": f"held-out tokens from {ds.get('source', 'teacher-generated synthetic data')}; static {args.eval_noise} programming noise",
              "student_analog": evaluate_noise(student, ds["eval"], device, args.eval_sigmas,
                                                args.eval_seeds, args.eval_noise, args.pcm_tile_size)}
    from comparison_report import enrich_report, save_tables
    enrich_report(report, cfg)
    write_json(out / "metrics.json", report)
    save_tables(out / "comparison", report)
    from tracking import log_final
    log_final(run, report)
    print(f"Completed smoke test: {out / 'metrics.json'}", flush=True)


def evaluate(args):
    """Re-evaluate all three groups, using one dataset and paired noise seeds."""
    device = device_or_fail(args.device)
    checkpoint = Path(args.checkpoint)
    cfg = json.loads((checkpoint / "run_config.json").read_text())
    ds = torch.load(args.data, map_location="cpu", weights_only=True)
    if ds["model"] != cfg["model"]:
        raise ValueError("Evaluation tokenizer/model differs from checkpoint")
    if args.eval_sigmas is not None:
        cfg["eval_sigmas"] = args.eval_sigmas
    if args.eval_seeds is not None:
        cfg["eval_seeds"] = args.eval_seeds
    # Compatibility with earlier Gaussian-only checkpoints.
    cfg.setdefault("eval_noise", "gaussian")
    cfg.setdefault("pcm_tile_size", -1)
    if args.eval_noise is not None:
        cfg["eval_noise"] = args.eval_noise
    report_path = checkpoint / args.report_name
    if report_path.exists():
        raise FileExistsError(f"Use a new --report-name: {report_path}")
    torch.manual_seed(cfg["seed"])
    teacher = load_base(cfg["model"], device, cfg.get("model_commit")).eval().requires_grad_(False)
    teacher_result = perplexity(teacher, ds["eval"], device)
    baseline = load_base(cfg["model"], device, cfg.get("model_commit"))
    analogize(baseline, cfg)
    from analog_silu import calibrate
    calibration_ds = dict(ds)
    if cfg.get("train_seq_len"):
        calibration_ds["train"] = ds["train"][:, :cfg["train_seq_len"]]
    calibrate(baseline, teacher, calibration_ds["train"], device,
              cfg["baseline_calibration_batches"], cfg.get("activation_range_rms", 6.))
    before = baseline_student(baseline, calibration_ds, device, cfg)
    del teacher, baseline
    student, _ = restore(checkpoint, device, args.weights)
    after = evaluate_noise(student, ds["eval"], device, cfg["eval_sigmas"], cfg["eval_seeds"],
                           cfg["eval_noise"], cfg["pcm_tile_size"])
    report = {"weights":args.weights, "teacher_digital": teacher_result, "student_before": before,
              "student_analog": after, "evaluation": f"held-out tokens from {ds.get('source', 'teacher-generated synthetic data')}; static {cfg['eval_noise']} programming noise",
              "baseline_calibration_batches": cfg["baseline_calibration_batches"],
              "loss_type": cfg["loss"], "data": str(args.data)}
    from comparison_report import enrich_report, save_tables
    enrich_report(report, cfg)
    write_json(report_path, report)
    save_tables(report_path.with_suffix(""), report)
    os.environ.setdefault("WANDB_CACHE_DIR", str(Path(".cache/wandb").resolve()))
    Path(os.environ["WANDB_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    import wandb
    from tracking import log_comparison
    Path(args.wandb_dir).mkdir(parents=True, exist_ok=True)
    with wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                    name=args.wandb_name or f"{checkpoint.name}-eval", mode=args.wandb_mode,
                    dir=args.wandb_dir, config=cfg, job_type="evaluation") as run:
        log_comparison(run, report)
    print(json.dumps(report, indent=2))


def infer(args):
    device = device_or_fail(args.device)
    model, _ = restore(args.checkpoint, device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    x = tokenizer.apply_chat_template([{"role": "user", "content": args.prompt}],
                                     add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
    with torch.inference_mode(), amp(device):
        result = model.generate(**x, do_sample=False, max_new_tokens=64, use_cache=True)
    print(tokenizer.decode(result[0, x.input_ids.shape[1]:], skip_special_tokens=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model", default=MODEL)
    g.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    g.add_argument("--seq-len", type=int, default=512)
    g.add_argument("--train-blocks", type=int, default=32)
    g.add_argument("--eval-blocks", type=int, default=4)
    g.add_argument("--generation-batch-size", type=int, default=1,
                   help="Parallel sequences; run_distill.sh defaults to 8, halves on CUDA OOM")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--output", default="data/smollm-smoke.pt")
    g.set_defaults(func=generate)
    t = sub.add_parser("train")
    t.add_argument("--model", default=MODEL)
    t.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    t.add_argument("--data", default="data/smollm-smoke.pt")
    t.add_argument("--output", default="runs/smollm-smoke")
    t.add_argument("--steps", type=int, default=20)
    t.add_argument("--selection-from-eval", action="store_true", help="The data eval split is VALIDATION only; select best here and test on a separate file after training")
    t.add_argument("--validation-data", default=None, help="Separate teacher dataset; its train split is used ONLY for checkpoint selection")
    t.add_argument("--save-every", type=int, default=100)
    t.add_argument("--validation-every", type=int, default=None, help="Independent best-checkpoint selection interval; default follows save-every")
    t.add_argument("--keep-checkpoints", type=int, default=2)
    t.add_argument("--loss", choices=["kl"], default="kl",
                   help="Only paper-style soft-target KL distillation is supported")
    t.add_argument("--activation-mode", choices=["ideal", "noise_only", "analog_curve", "analog_full"], default="ideal")
    t.add_argument("--activation-layers", default="all", help="all, front, middle, back, first:N, or zero-based comma-separated indices")
    t.add_argument("--activation-noise", type=float, default=.01, help="Dynamic output noise / calibrated per-layer SiLU output RMS")
    t.add_argument("--activation-gain-std", type=float, default=0.)
    t.add_argument("--activation-offset-std", type=float, default=0., help="Static offset in normalized input/output coordinates")
    t.add_argument("--activation-segments", type=int, default=16)
    t.add_argument("--activation-range-rms", type=float, default=6., help="Input range = multiplier times clean training input RMS")
    t.add_argument("--activation-output-bound", type=float, default=8., help="Symmetric output saturation in calibrated output RMS units")
    t.add_argument("--data-policy", choices=["offline", "on-policy"], default="offline")
    t.add_argument("--weight-clipping", choices=["on", "off"], default="on",
                   help="Disable only post-optimizer clipping, retaining quantizer scaling")
    t.add_argument("--precalibrate-ranges", action="store_true",
                   help="Calibrate before training and freeze data-based initialization; ranges remain learnable")
    t.add_argument("--train-seq-len", type=int, default=None)
    t.add_argument("--eval-seq-len", type=int, default=None)
    t.add_argument("--max-eval-blocks", type=int, default=None)
    t.add_argument("--accumulation", type=int, default=1)
    t.add_argument("--range-init-batches", type=int, default=4)
    t.add_argument("--noise-std", type=float, default=0.03)
    t.add_argument("--clip-sigma", type=float, default=2.5)
    t.add_argument("--lr", type=float, default=5e-7)
    t.add_argument("--warmup-ratio", type=float, default=0.016)
    t.add_argument("--lr-end", type=float, default=1e-7)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--baseline-calibration-batches", type=int, default=32)
    t.add_argument("--eval-sigmas", type=float, nargs="+", default=[0.0, 0.03])
    t.add_argument("--eval-seeds", type=int, nargs="+", default=list(range(10)))
    t.add_argument("--eval-noise", choices=["pcm", "gaussian"], default="pcm")
    t.add_argument("--pcm-tile-size", type=int, default=-1,
                   help="PCM mapping along input dimension; -1 matches untiled training config")
    t.set_defaults(func=train)
    e = sub.add_parser("eval")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--weights", choices=["analog_state.pt", "last_model.pt", "best_model.pt"], default="analog_state.pt")
    e.add_argument("--data", required=True)
    e.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    e.add_argument("--eval-sigmas", type=float, nargs="+", default=None)
    e.add_argument("--eval-seeds", type=int, nargs="+", default=None)
    e.add_argument("--eval-noise", choices=["pcm", "gaussian"], default=None)
    e.add_argument("--report-name", default="evaluation.json")
    e.set_defaults(func=evaluate)
    for command in (t, e):
        command.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "analog-smollm"))
        command.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
        command.add_argument("--wandb-name", default=None)
        command.add_argument("--wandb-mode", choices=["online", "offline", "disabled"],
                             default=os.environ.get("WANDB_MODE", "online"))
        command.add_argument("--wandb-dir", default="runs/wandb-logs")
    i = sub.add_parser("infer")
    i.add_argument("--checkpoint", default="runs/smollm-smoke")
    i.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    i.add_argument("--prompt", default="Explain why the sky is blue in two sentences.")
    i.set_defaults(func=infer)
    args = parser.parse_args()
    for key in ("save_every", "validation_every", "keep_checkpoints", "steps", "accumulation", "train_blocks", "eval_blocks", "baseline_calibration_batches", "generation_batch_size"):
        if getattr(args, key, None) is not None and getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if hasattr(args, "seq_len") and args.seq_len < 2:
        parser.error("seq_len must be at least 2")
    if hasattr(args, "range_init_batches") and args.range_init_batches < 0:
        parser.error("range_init_batches cannot be negative")
    if getattr(args, "eval_sigmas", None) and any(s < 0 or not math.isfinite(s) for s in args.eval_sigmas):
        parser.error("eval_sigmas must be finite and nonnegative")
    if hasattr(args, "warmup_ratio") and not 0 <= args.warmup_ratio < 1:
        parser.error("warmup_ratio must be in [0, 1)")
    if hasattr(args, "lr_end") and not 0 <= args.lr_end < args.lr:
        parser.error("Require 0 <= lr_end < lr")
    for key in ("train_seq_len", "eval_seq_len"):
        if getattr(args, key, None) is not None and getattr(args, key) < 2:
            parser.error(f"{key} must be at least 2")
    if getattr(args, "max_eval_blocks", None) is not None and args.max_eval_blocks < 1:
        parser.error("max_eval_blocks must be positive")
    for key in ("activation_noise", "activation_gain_std", "activation_offset_std"):
        value = getattr(args, key, 0.)
        if not math.isfinite(value) or value < 0: parser.error(f"{key} must be finite and nonnegative")
    for key in ("activation_range_rms", "activation_output_bound", "activation_segments"):
        value = getattr(args, key, 1.)
        if not math.isfinite(value) or value <= 0: parser.error(f"{key} must be positive and finite")
    if getattr(args, "eval_seeds", None) is not None and len(set(args.eval_seeds)) != len(args.eval_seeds):
        parser.error("Evaluation seeds must be unique")
    args.func(args)


if __name__ == "__main__":
    main()
