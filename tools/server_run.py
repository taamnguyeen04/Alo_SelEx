"""Run Alo_SelEx (+ProtoTail) directly on a Linux GPU server with Kaggle parity.

Reuses CONFIG_MAPPING, ENV_VAR, BACKBONES, build_command, and validate from
kaggle_run_selex.py so every run uses the exact same flags (--fp16 True,
--test_eval_interval 10, --save_freq 10, unified *_ssb_* splits, etc.).

Examples (nrc-a6000, 3x RTX A6000):
    nohup python tools/server_run.py --gpu 1 --exp base --dataset in100 --seed 1 --tag eb \\
      --output-dir /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/ebward_outputs --no-tee \\
      > /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/ebward_logs/selex-base-in100-s1-eb.log 2>&1 &

    nohup python tools/server_run.py --gpu 2 --exp base --dataset cub --imb-ratio 10 --seed 1 --tag eb \\
      --data-root /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/data \\
      --output-dir /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/ebward_outputs --no-tee \\
      > /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/ebward_logs/selex-base-cub-i10-s1-eb.log 2>&1 &
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kaggle_run_selex import (  # noqa: E402
    BACKBONES,
    CONFIG_MAPPING,
    ENV_VAR,
    FIXED_LT_DATASETS,
    build_command,
    map_dataset_name,
    resolve_imb_split_dir,
    validate,
)

SERVER_BASE = Path("/media/RAID5Array/backup_home/tindd4/Alo_SimGCD")

EXP_SPECS: dict[str, str] = {
    "base": "Base",
    "xce": "XCE",
    "pseudo": "Pseudo",
    "proto": "Prototype",
    "prototail": "Prototype_Tailaware",
    "full-wo-tail": "Full_wo_Tail",
    "full": "Full",
}

SHORT_DATASET = {
    "imagenet_100": "in100",
    "cub": "cub",
    "scars": "cars",
    "aircraft": "aircraft",
    "cifar100": "cifar100",
    "cifar10": "cifar10",
    "herbarium_19": "herb19",
}

SERVER_DATA_CANDIDATES: dict[str, tuple[Path, ...]] = {
    "imagenet_100": (SERVER_BASE / "imagenet100", SERVER_BASE / "data" / "imagenet100"),
    "cifar100": (SERVER_BASE / "cifar100", SERVER_BASE / "data" / "cifar100"),
    "cifar10": (SERVER_BASE / "cifar10", SERVER_BASE / "data" / "cifar10"),
    "cub": (SERVER_BASE / "data", SERVER_BASE / "data" / "cub", SERVER_BASE / "cub", SERVER_BASE),
    "scars": (SERVER_BASE / "data" / "cars", SERVER_BASE / "cars", SERVER_BASE / "data" / "stanford_cars"),
    "aircraft": (
        SERVER_BASE / "data" / "fgvc-aircraft-2013b",
        SERVER_BASE / "fgvc-aircraft-2013b",
        SERVER_BASE / "data" / "aircraft" / "fgvc-aircraft-2013b",
        SERVER_BASE / "data" / "aircraft",
    ),
    "herbarium_19": (
        SERVER_BASE / "herbarium19",
        SERVER_BASE / "data" / "herbarium19",
        SERVER_BASE / "herbarium_19",
        SERVER_BASE / "data" / "herbarium_19",
        SERVER_BASE / "Herbarium 19",
        SERVER_BASE / "data" / "Herbarium 19",
    ),
}


def _normalize_data_root(dataset_name: str, path: Path) -> Path:
    if dataset_name == "cub" and path.name == "CUB_200_2011" and (path / "images.txt").is_file():
        return path.parent
    if dataset_name == "aircraft" and (path / "fgvc-aircraft-2013b" / "data" / "images_variant_trainval.txt").is_file():
        return path / "fgvc-aircraft-2013b"
    return path


def _auto_data_root(dataset_name: str) -> Path | None:
    env_key = ENV_VAR.get(dataset_name)
    if env_key and os.environ.get(env_key):
        p = _normalize_data_root(dataset_name, Path(os.environ[env_key]))
        if p.is_dir():
            return p
    for cand in SERVER_DATA_CANDIDATES.get(dataset_name, ()):
        if dataset_name == "cub":
            if (cand / "CUB_200_2011" / "images.txt").is_file():
                return cand
        elif dataset_name == "aircraft":
            if (cand / "data" / "images_variant_trainval.txt").is_file():
                return cand
            if (cand / "fgvc-aircraft-2013b" / "data" / "images_variant_trainval.txt").is_file():
                return cand / "fgvc-aircraft-2013b"
        elif cand.is_dir():
            return cand
    return None


def _resolve_weights(backbone: str, override: str | None, *, download_if_missing: bool) -> tuple[str, Path]:
    _, env_var, fname, url = BACKBONES[backbone]
    if override:
        p = Path(override)
        if not p.is_file() and download_if_missing:
            raise SystemExit(f"[ServerRun:SelEx] --weights not found: {p}")
        return env_var, p

    candidates = []
    if os.environ.get(env_var):
        candidates.append(Path(os.environ[env_var]))
    candidates.extend([
        SERVER_BASE / "pretrained" / fname,
        REPO / "pretrained_models" / "dino" / fname,
    ])
    for cand in candidates:
        if cand.is_file():
            return env_var, cand

    dst = (SERVER_BASE / "pretrained" / fname) if SERVER_BASE.is_dir() else (REPO / "pretrained_models" / "dino" / fname)
    if download_if_missing:
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"[ServerRun:SelEx] {fname} not found -> downloading {url} to {dst}", flush=True)
        import torch
        torch.hub.download_url_to_file(url, str(dst), progress=False)
    return env_var, dst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", default="base", choices=sorted(EXP_SPECS),
                        help="Experiment shortcut (default: base)")
    parser.add_argument("--config", choices=list(CONFIG_MAPPING), default=None,
                        help="Optional explicit SelEx config override")
    parser.add_argument("--dataset", required=True,
                        help="in100 | cub | cars | aircraft | herbarium19 | cifar100 | cifar10")
    parser.add_argument("--imb-ratio", type=int, default=None,
                        help="Long-tail IR for cub/cars/aircraft (e.g. 10 or 20); omit for in100")
    parser.add_argument("--backbone", choices=list(BACKBONES), default="dinov2_reg4")
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to pretrained backbone .pth (auto-detected/downloaded if omitted)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tag", default="eb")
    parser.add_argument("--epochs", type=int, default=None, help="Default: SelEx per-dataset config.py")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--test-eval-interval", type=int, default=10)
    parser.add_argument("--save-freq", type=int, default=10)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--final-kmeans-seeds", default="0,1,2,3,4")
    parser.add_argument("--aux-detach-global", action="store_true", default=False)
    parser.add_argument("--aux-detach-patches", action="store_true", default=False)
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--gpu", type=str, default=None, help="CUDA_VISIBLE_DEVICES value (e.g. 0, 1, 2)")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--log-dir", type=str, default=None)
    parser.add_argument("--no-tee", action="store_true", help="Do not write a separate log file in --log-dir")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the launch command without training")
    args = parser.parse_args()

    raw_ds = "imagenet_100" if args.dataset.strip().lower() in ("in100", "in-100", "in_100") else args.dataset
    dataset_name = map_dataset_name(raw_ds)
    imb_ratio = None if dataset_name in FIXED_LT_DATASETS else args.imb_ratio
    config_name = args.config or EXP_SPECS[args.exp]

    ds_short = SHORT_DATASET.get(dataset_name, dataset_name)
    imb_part = f"-i{imb_ratio}" if imb_ratio is not None else ""
    slug = f"selex-{args.exp}-{ds_short}{imb_part}-s{args.seed}-{args.tag}"

    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif SERVER_BASE.is_dir():
        output_dir = SERVER_BASE / "ebward_outputs"
    else:
        output_dir = REPO / "outputs"

    if args.log_dir:
        log_dir = Path(args.log_dir)
    elif SERVER_BASE.is_dir():
        log_dir = SERVER_BASE / "ebward_logs"
    else:
        log_dir = REPO / "logs"

    if args.data_root:
        data_root: Path | None = _normalize_data_root(dataset_name, Path(args.data_root))
    else:
        data_root = _auto_data_root(dataset_name)

    if data_root is None and not args.dry_run:
        raise SystemExit(
            f"[ServerRun:SelEx] Could not auto-detect --data-root for {dataset_name!r} "
            f"(checked {SERVER_DATA_CANDIDATES.get(dataset_name, ())}). Pass --data-root explicitly."
        )

    runner_ns = argparse.Namespace(
        dataset_name=dataset_name,
        imb_ratio=imb_ratio,
        config=config_name,
        backbone=args.backbone,
        seed=args.seed,
        epochs=args.epochs,
        num_workers=args.num_workers,
        test_eval_interval=args.test_eval_interval,
        save_freq=args.save_freq,
        fp16=args.fp16,
        final_kmeans_seeds=args.final_kmeans_seeds,
        aux_detach_global=args.aux_detach_global,
        aux_detach_patches=args.aux_detach_patches,
        extra_args=args.extra_args,
        run_name=slug,
        exp_root=str(output_dir),
    )

    cmd = build_command(runner_ns)
    validate(cmd, REPO, runner_ns)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["SELEX_DINO_V1"] = BACKBONES[args.backbone][0]
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    w_env, w_path = _resolve_weights(args.backbone, args.weights, download_if_missing=(not args.dry_run))
    env[w_env] = str(w_path)

    env_var = ENV_VAR.get(dataset_name)
    if env_var and data_root is not None:
        env[env_var] = str(data_root)

    train_cwd = REPO / "methods" / "contrastive_training"
    split_dir = resolve_imb_split_dir(REPO, dataset_name, imb_ratio) if imb_ratio is not None else None
    gpu_info = f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}" if "CUDA_VISIBLE_DEVICES" in env else "CUDA_VISIBLE_DEVICES=<default>"
    print(f"[ServerRun:SelEx] slug={slug} | {gpu_info}", flush=True)
    print(f"[ServerRun:SelEx] SELEX_DINO_V1={env['SELEX_DINO_V1']} | {w_env}={w_path}", flush=True)
    print(f"[ServerRun:SelEx] {env_var}={data_root or '<pass --data-root on server>'}", flush=True)
    if split_dir is not None:
        print(f"[ServerRun:SelEx] split_dir={split_dir.name}", flush=True)
    print(f"[ServerRun:SelEx] output_dir={output_dir}", flush=True)
    if not args.no_tee:
        print(f"[ServerRun:SelEx] log_file={log_dir / f'{slug}.log'}", flush=True)
    print("[Runner] cwd:", train_cwd, flush=True)
    print("[Runner] launch:", " ".join(cmd), flush=True)

    if args.dry_run:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.no_tee:
        res = subprocess.run(cmd, cwd=str(train_cwd), env=env)
        print("[Runner] exit code:", res.returncode, flush=True)
        sys.exit(res.returncode)

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{slug}.log"
    with log_path.open("w", encoding="utf-8", buffering=1) as log_handle:
        log_handle.write(f"[Runner] launch: {' '.join(cmd)}\n")
        proc = subprocess.Popen(
            cmd,
            cwd=str(train_cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_handle.write(line)
        rc = proc.wait()
        footer = f"[Runner] exit code: {rc}\n"
        sys.stdout.write(footer)
        log_handle.write(footer)
    sys.exit(rc)


if __name__ == "__main__":
    main()
