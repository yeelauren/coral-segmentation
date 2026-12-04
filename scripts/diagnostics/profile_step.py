#!/usr/bin/env python
"""Profile MermaidSeg training steps with torch.profiler and time the model's stages.

Builds the run from a run YAML through ``mermaidseg.experiment.Experiment`` (same datasets,
registry and model as ``scripts/train.py``), then:

1. Profiles a few training steps (``wait`` + ``warmup`` + ``active``), each split into
   ``data_loading``, ``forward`` and ``backward_optimizer`` regions, and writes
   ``operators.txt`` (operator tables by CPU time, CUDA time, memory and input shape) and
   ``trace.json`` (open in https://ui.perfetto.dev or chrome://tracing).
2. Times the encoder, a no-grad forward pass and a full train step with
   ``torch.utils.benchmark`` and writes ``benchmarks.txt``.

This complements the per-epoch wall-clock metrics the Logger records (``data_loading_sec``,
``forward_sec``, ``backward_sec``) with operator-level detail.

On CUDA the region summary also reports GPU time and the report includes peak GPU memory.
On MPS the profiler records no device activity, so only the CPU-side split is reported; each
region synchronises the GPU at its end, so that split still reflects where the time went.

``--data real`` (default) pulls batches from the run's train loader, so data loading is part
of the profile. ``--data synthetic`` feeds random tensors to a model built straight from the
configs (standard training mode only), isolating compute from I/O and needing no dataset.

Examples::

    # Offline, on the local CoralNet subset (see mermaidseg/datasets/coralnet_local/README.md)
    uv run python scripts/diagnostics/profile_step.py configs/runs/local_coralnet_lora_r8.yaml

    # Compute only, no data access
    uv run python scripts/diagnostics/profile_step.py sagemaker/runs/dinov3_lora_qv_r8.yaml \\
        --data synthetic --batch-size 4
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
from collections.abc import Iterator
from pathlib import Path

import torch
import yaml
from torch.autograd import DeviceType
from torch.utils import benchmark

from mermaidseg.experiment import Experiment
from mermaidseg.model.meta import MetaModel

Batch = tuple[torch.Tensor, torch.Tensor]


def apply_job_env(run_yaml: str | os.PathLike[str]) -> dict:
    """Export the run YAML's ``job.env`` (e.g. the CoralNet annotations release), which
    ``Experiment.from_run_yaml`` ignores but some datasets read at construction."""
    raw = yaml.safe_load(os.path.expandvars(Path(run_yaml).read_text()))
    env = (raw.get("job") or {}).get("env") or {}
    for key, value in env.items():
        os.environ[key] = str(value)
    return env


def build_synthetic_meta_model(config, device: str | torch.device) -> MetaModel:
    """Build a standard-mode MetaModel straight from the configs, without datasets.

    Labels are fed already in target space (no source->target lookup), so the class count
    is ``len(class_subset) + 1`` (background). Concept modes need a registry-derived concept
    lookup, and dual models a morphology lookup, so they are only supported with real data.
    """
    training_mode = config.training.get("training_mode")
    if training_mode != "standard":
        raise ValueError(
            f"--data synthetic supports training_mode 'standard' only, not {training_mode!r}; "
            "use --data real."
        )
    if str(config.model.get("name", "")).startswith("LinearDual"):
        raise ValueError("--data synthetic does not support dual models; use --data real.")
    loss_type = (config.training.get("loss") or {}).get("type")
    if loss_type in ("TaxonomicalLoss", "DualTaxonomicalLoss"):
        raise ValueError(
            f"--data synthetic does not support {loss_type} (it needs the registry's class "
            "names and hierarchy); use --data real."
        )
    class_subset = config.training.get("class_subset") or []
    if not class_subset:
        raise ValueError("--data synthetic needs training.class_subset to size the head.")
    return MetaModel(
        run_name=config.get("run_name") or "profile",
        num_classes=len(class_subset) + 1,
        device=device,
        model_kwargs=config.model.copy(),
        training_kwargs=config.training.copy(),
    )


def synthetic_batches(
    num_batches: int,
    batch_size: int,
    input_size: tuple[int, int],
    num_classes: int,
    seed: int = 0,
) -> list[Batch]:
    """Random normalised images and dense target labels in ``[0, num_classes)``."""
    generator = torch.Generator().manual_seed(seed)
    height, width = input_size
    return [
        (
            torch.randn(batch_size, 3, height, width, generator=generator),
            torch.randint(0, num_classes, (batch_size, height, width), generator=generator),
        )
        for _ in range(num_batches)
    ]


def _synchronize(device: str | torch.device) -> None:
    """Wait for queued GPU work so it is charged to the region that launched it.

    Without this, the forward pass's kernels finish inside the next region (``_optimizer_step``
    starts with ``torch.isfinite(loss)``, which blocks), and benchmarks time only the launch.
    """
    device_type = torch.device(device).type
    if device_type == "cuda":
        torch.cuda.synchronize()
    elif device_type == "mps":
        torch.mps.synchronize()


def _prepare_for_training(meta_model: MetaModel) -> None:
    """Match the start of ``MetaModel._run_epoch`` for the train role."""
    meta_model.model.train(True)
    if meta_model.freeze_encoder and hasattr(meta_model.model, "freeze_encoder"):
        meta_model.model.freeze_encoder()


def train_step(meta_model: MetaModel, images: torch.Tensor, labels: torch.Tensor) -> float | None:
    """One optimisation step, mirroring the train body of ``MetaModel._run_epoch``.

    ``labels`` are source labels (real data) or target labels (synthetic, where the model
    has no lookup and maps them as identity). Returns the loss, or ``None`` for an empty
    batch (every item failed to load).
    """
    if images.numel() == 0:
        return None
    images = images.to(meta_model.device).float()
    source_labels = labels.long().to(meta_model.device)
    target_labels = meta_model._to_target_labels(source_labels)
    target_concepts = (
        meta_model._to_concept_labels(source_labels) if meta_model.has_concepts else None
    )
    with torch.profiler.record_function("forward"):
        loss, _, _, _ = meta_model.batch_predict_loss(
            images, target_labels, target_concepts, source_labels=source_labels
        )
        _synchronize(meta_model.device)
    with torch.profiler.record_function("backward_optimizer"):
        if meta_model._optimizer_step(loss):
            meta_model._step_warmup_scheduler()
        _synchronize(meta_model.device)
    return float(loss.item())


STEP_REGIONS = ("data_loading", "forward", "backward_optimizer")


def _region_summary(averages, active: int, use_cuda: bool) -> str:
    """Mean time per profiled step for each step region, always shown even when a region is
    too cheap to make the operator tables (e.g. data loading with synthetic batches)."""
    # key_averages() keeps CPU and device events with the same name apart; the CPU-side
    # annotation carries the region's wall time and its children's device time.
    by_name = {event.key: event for event in averages if event.device_type == DeviceType.CPU}
    lines = [f"{'region':<20} {'CPU ms':>10}" + (f" {'CUDA ms':>10}" if use_cuda else "")]
    for name in STEP_REGIONS:
        event = by_name.get(name)
        cpu_ms = event.cpu_time_total / 1000 / active if event else 0.0
        line = f"{name:<20} {cpu_ms:>10.2f}"
        if use_cuda:
            cuda_ms = event.device_time_total / 1000 / active if event else 0.0
            line += f" {cuda_ms:>10.2f}"
        lines.append(line)
    return "\n".join(lines)


def profile_steps(
    meta_model: MetaModel,
    batches: Iterator[Batch],
    *,
    wait: int,
    warmup: int,
    active: int,
    out_dir: Path,
) -> str:
    """Profile ``wait + warmup + active`` training steps; write ``trace.json`` and
    ``operators.txt`` to ``out_dir`` and return the operator tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "trace.json"
    use_cuda = torch.cuda.is_available()
    activities = [torch.profiler.ProfilerActivity.CPU]
    if use_cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    _prepare_for_training(meta_model)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    with torch.profiler.profile(
        activities=activities,
        schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
        on_trace_ready=lambda prof: prof.export_chrome_trace(str(trace_path)),
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        for _ in range(wait + warmup + active):
            with torch.profiler.record_function("data_loading"):
                images, labels = next(batches)
            train_step(meta_model, images, labels)
            prof.step()

    averages = prof.key_averages()
    sections = [
        ("Step regions (per step)", _region_summary(averages, active, use_cuda)),
    ]
    if use_cuda:
        peak_gb = torch.cuda.max_memory_allocated() / 1024**3
        sections.append(("Peak CUDA memory", f"{peak_gb:.2f} GB allocated (all profiled steps)"))
    sections += [
        ("CPU time", averages.table(sort_by="cpu_time_total", row_limit=25)),
    ]
    if use_cuda:
        sections.append(("CUDA time", averages.table(sort_by="device_time_total", row_limit=25)))
    memory_key = "self_device_memory_usage" if use_cuda else "self_cpu_memory_usage"
    sections.append(("Memory", averages.table(sort_by=memory_key, row_limit=20)))
    shape_sort = "device_time_total" if use_cuda else "cpu_time_total"
    sections.append(
        (
            "By input shape",
            prof.key_averages(group_by_input_shape=True).table(sort_by=shape_sort, row_limit=15),
        )
    )
    report = "\n\n".join(f"== {title} ==\n{table}" for title, table in sections)
    (out_dir / "operators.txt").write_text(report)
    return report


def microbenchmarks(
    meta_model: MetaModel,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    min_run_time: float = 2.0,
) -> str:
    """Time the encoder (if the model has one), a no-grad forward pass and a full train
    step on one batch; return the ``torch.utils.benchmark`` comparison table."""
    model = meta_model.model
    images_dev = images.to(meta_model.device).float()

    # benchmark.Timer synchronises CUDA itself but not MPS, so wait explicitly.
    @torch.no_grad()
    def encoder():
        with meta_model._autocast():
            out = model.encoder(images_dev)
        _synchronize(meta_model.device)
        return out

    @torch.no_grad()
    def forward():
        with meta_model._autocast():
            out = model(images_dev)
        _synchronize(meta_model.device)
        return out

    def step():
        return train_step(meta_model, images, labels)

    cases = []
    if hasattr(model, "encoder"):
        cases.append(("encoder", encoder))
    cases += [("forward (no grad)", forward), ("train step", step)]

    _prepare_for_training(meta_model)
    sub_label = f"batch {images.shape[0]}, {images.shape[-2]}x{images.shape[-1]}"
    results = [
        benchmark.Timer(
            stmt="fn()",
            globals={"fn": fn},
            label=type(model).__name__,
            sub_label=sub_label,
            description=name,
            # Timer defaults to 1 thread; match the process so times are comparable to training.
            num_threads=torch.get_num_threads(),
        ).blocked_autorange(min_run_time=min_run_time)
        for name, fn in cases
    ]
    return str(benchmark.Compare(results))


def _cycle(loader) -> Iterator[Batch]:
    """Yield batches from ``loader`` forever, re-iterating when it is exhausted. Empty
    batches (every item failed to load) are passed through; ``train_step`` skips them."""
    if len(loader) == 0:
        raise ValueError("The train loader has no batches (batch size larger than the dataset?).")
    yield from itertools.chain.from_iterable(itertools.repeat(loader))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_yaml", help="run YAML whose config: block defines the run")
    parser.add_argument("--data", choices=("real", "synthetic"), default="real")
    parser.add_argument("--batch-size", type=int, default=None, help="default: training config")
    parser.add_argument("--num-workers", type=int, default=None, help="real data only")
    parser.add_argument(
        "--device", default=None, help="cuda, mps or cpu (default: cuda if available)"
    )
    parser.add_argument("--wait", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--active", type=int, default=3)
    parser.add_argument("--bench-time", type=float, default=2.0, help="seconds per benchmark")
    parser.add_argument("--no-bench", action="store_true", help="skip the microbenchmarks")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)

    apply_job_env(args.run_yaml)
    device = torch.device(args.device) if args.device else None
    experiment = Experiment.from_run_yaml(args.run_yaml, device=device)
    config = experiment.config
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    if args.num_workers is not None:
        experiment.spec.overrides.num_workers = args.num_workers
    steps = args.wait + args.warmup + args.active

    if args.data == "synthetic":
        meta_model = build_synthetic_meta_model(config, experiment.device)
        batches = synthetic_batches(
            steps + 1,
            config.training.batch_size,
            tuple(config.model.input_size),
            meta_model.num_classes,
        )
        batch_iter = iter(batches[:steps])
        bench_batch = batches[-1]
    else:
        meta_model = experiment.meta_model()
        train_loader, _ = experiment.dataloaders()
        batch_iter = _cycle(train_loader)
        bench_batch = next(batch_iter)
        while bench_batch[0].numel() == 0:  # every item failed to load; try the next batch
            bench_batch = next(batch_iter)

    run_name = config.get("run_name") or Path(args.run_yaml).stem
    out_dir = args.out_dir or Path("logs/profile") / f"{run_name}-{time.strftime('%Y%m%d_%H%M%S')}"
    print(f"device: {experiment.device}  data: {args.data}  out: {out_dir}")

    print(
        profile_steps(
            meta_model,
            batch_iter,
            wait=args.wait,
            warmup=args.warmup,
            active=args.active,
            out_dir=out_dir,
        )
    )
    if not args.no_bench:
        table = microbenchmarks(meta_model, *bench_batch, min_run_time=args.bench_time)
        (out_dir / "benchmarks.txt").write_text(table)
        print(table)
    print(
        f"\nWrote {out_dir}/operators.txt, trace.json"
        + ("" if args.no_bench else ", benchmarks.txt")
    )


if __name__ == "__main__":
    main()
