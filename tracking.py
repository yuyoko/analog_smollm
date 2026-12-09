"""W&B logging of metrics/config only; no model weights or training text upload."""
import statistics


def log_noise_results(run, group_name, rows):
    import wandb

    run.log({f"eval/{group_name}_noise_runs": wandb.Table(
        columns=["noise_model", "sigma", "seed", "nll", "perplexity", "tokens"],
        data=[[r.get("noise_model", "gaussian"), *[r[k] for k in ("sigma", "seed", "nll", "perplexity", "tokens")]] for r in rows])})
    for sigma in sorted({r["sigma"] for r in rows}):
        group = [r for r in rows if r["sigma"] == sigma]
        for metric in ("nll", "perplexity"):
            values = [r[metric] for r in group if r[metric] is not None]
            condition = "pcm" if sigma is None else f"sigma_{sigma:g}"
            prefix = f"eval/{group_name}/{condition}/{metric}"
            run.summary[f"{prefix}_valid_runs"] = len(values)
            if values:
                run.summary[f"{prefix}_mean"] = statistics.mean(values)
                # Sample standard deviation across noise seeds, not standard error.
                run.summary[f"{prefix}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0


def log_comparison(run, report):
    import wandb

    teacher = report["teacher_digital"]
    run.log({f"eval/teacher/{k}": v for k, v in teacher.items()})
    for k, v in teacher.items():
        run.summary[f"eval/teacher/{k}"] = v
    table = [["teacher_digital", "none", 0.0, None, teacher["nll"], teacher["perplexity"]]]
    for group, key in (("student_before", "student_before"), ("student_after", "student_analog")):
        if key in report:
            rows = report[key]
            log_noise_results(run, group, rows)
            table.extend([[group, r.get("noise_model", "gaussian"), r["sigma"], r["seed"], r["nll"], r["perplexity"]] for r in rows])
    run.log({"eval/three_way_comparison": wandb.Table(
        columns=["model", "noise_model", "sigma", "seed", "nll", "perplexity"], data=table)})
    if "paired_comparison" in report:
        rows = report["paired_comparison"]
        columns = ["model", "noise_model", "sigma", "seed", "nll", "perplexity", "tokens"]
        run.log({"eval/paired_seed_comparison": wandb.Table(
            columns=columns, data=[[r[k] for k in columns] for r in rows])})
        run.summary["seed_protocol"] = report["seed_protocol"]
        for r in report["summary"]:
            condition = "pcm" if r["sigma"] is None else f"sigma_{r['sigma']:g}"
            for metric in ("nll", "perplexity"):
                for stat in ("mean", "std"):
                    run.summary[f"paired/{r['model']}/{condition}/{metric}_{stat}"] = r[f"{metric}_{stat}"]
    run.summary["evaluation_protocol"] = report["evaluation"]
    run.summary["status"] = "completed"


def log_final(run, report):
    log_comparison(run, report)
    for key in ("train_tokens", "train_seconds", "train_tokens_per_second", "peak_allocated_gb"):
        run.summary[f"performance/{key}"] = report[key]
    for key in ("analog_layers", "input_range_gradient_observed", "reload_verified"):
        run.summary[f"checks/{key}"] = report[key]
    run.summary["evaluation_protocol"] = report["evaluation"]
    run.summary["status"] = "completed"
