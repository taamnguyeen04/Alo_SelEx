"""Push a SelEx (+ProtoTail) training job to Kaggle GPU (same pattern as BaCon's kaggle_push.py).

Packs THIS repo's trainer (methods/ + models/ + data/ + project_utils/ +
prototail/ + config.py + the target dataset's data_uq_idxs_bacon split) into a
base64 zip inside run_script.py,
writes kernel-metadata.json and runs `kaggle kernels push` ("Save & Run All"
in the background; you can turn your PC off). Before pushing, the runner is
executed locally with --dry-run so a bad flag fails here, not after the GPU
queue.

Examples:
    python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Base --seed 1
    python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Full --seed 1
    python kaggle_push.py --dataset-name scars --imb-ratio 10 --config Full --seed 1 --dry-run
Results: kaggle kernels output <user>/<slug> -p <dir>
    -> outputs/metric_learn_gcd/log/<run>/{final_metrics.json, effective_config.json, checkpoints/}
       + the kernel log (stdout) that kaggle saves next to it
"""

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from kaggle_run_selex import CONFIG_MAPPING, IMB_SPLIT_DIR, FIXED_LT_DATASETS, BACKBONES, map_dataset_name, resolve_imb_split_dir  # noqa: E402

CODE_FILES = ["kaggle_run_selex.py", "config.py"]
CODE_DIRS = ["data", "models", "project_utils", "prototail", "methods/contrastive_training", "methods/clustering"]
SKIP_SUFFIX = (".pyc", ".txt", ".png")


def _get_active_kaggle_username():
    try:
        import kaggle  # noqa: F401
        cfg = getattr(kaggle.api, "config_values", {}) or {}
        if cfg.get("username"):
            return str(cfg["username"])
    except Exception:
        pass
    for k in ("KAGGLE_USERNAME", "KAGGLE_USER_NAME", "KAGGLE_USER"):
        if os.environ.get(k):
            return os.environ[k]
    kj = Path.home() / ".kaggle" / "kaggle.json"
    if kj.is_file():
        try:
            return str(json.load(open(kj, encoding="utf-8"))["username"])
        except Exception:
            pass
    return "minhtmnguyntrn"


def build_bundle_b64(dataset, imb_ratio):
    buf = io.BytesIO()
    n = 0
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        def add(path, arc):
            nonlocal n
            data = path.read_bytes()
            if path.suffix == ".py":
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)   # upstream regex strings in slurm_out_parser.py
                    compile(data, str(path), "exec")    # syntax check before shipping
            z.writestr(arc, data)
            n += 1

        for f in CODE_FILES:
            add(REPO / f, f)
        for d in CODE_DIRS:
            for root, dirs, files in os.walk(REPO / d):
                dirs[:] = [x for x in dirs if x != "__pycache__"]
                for f in sorted(files):
                    if f.endswith(SKIP_SUFFIX):
                        continue
                    p = Path(root) / f
                    add(p, p.relative_to(REPO).as_posix())
        if dataset == "imagenet_100":
            splits_dir = REPO / "splits" / "imagenet100"
            if splits_dir.is_dir():
                for fname in ("imageNet_100_LT_train_cmc.txt", "ImageNet_100_test_cmc.txt"):
                    p = splits_dir / fname
                    if p.is_file():
                        add(p, p.relative_to(REPO).as_posix())
        elif imb_ratio is not None:
            split = resolve_imb_split_dir(REPO, dataset, imb_ratio)
            for p in sorted(split.iterdir()):
                if p.is_file():
                    add(p, p.relative_to(REPO).as_posix())
    raw = buf.getvalue()
    print(f"[bundle] {n} files, {len(raw) / 1024:.1f} KB zipped")
    return base64.b64encode(raw).decode("ascii")


def main():
    ap = argparse.ArgumentParser(description="Push SelEx (+ProtoTail) training to Kaggle GPU")
    ap.add_argument("--dataset-name", "--dataset_name", dest="dataset_name", default="cub")
    ap.add_argument("--imb-ratio", "--imb_ratio", dest="imb_ratio", type=int, default=None,
                    help="cub: 1/10/20/50, scars: 10. Omit for the balanced SSB split.")
    ap.add_argument("--config", choices=list(CONFIG_MAPPING), default="Base")
    ap.add_argument("--epochs", type=int, default=None, help="default: SelEx per-dataset value (config.py)")
    ap.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=2)
    ap.add_argument("--test-eval-interval", dest="test_eval_interval", type=int, default=10)
    ap.add_argument("--save-freq", dest="save_freq", type=int, default=10)
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                    help="Safe AMP FP16 (backbone+proj fp16, losses fp32). Pass --no-fp16 for pure fp32.")
    ap.add_argument("--seed", type=int, default=1, help="SelEx reports seeds 1-3")
    ap.add_argument("--backbone", choices=list(BACKBONES), default="dinov2_reg4")
    ap.add_argument("--final-kmeans-seeds", dest="final_kmeans_seeds", default="0,1,2,3,4")
    ap.add_argument("--aux-detach-global", dest="aux_detach_global", action="store_true")
    ap.add_argument("--aux-detach-patches", dest="aux_detach_patches", action="store_true")
    ap.add_argument("--extra-args", dest="extra_args", default="", help="raw extra contrastive_training.py flags")
    ap.add_argument("--exp-name-suffix", dest="exp_name_suffix", default="")
    ap.add_argument("--kaggle-user", dest="kaggle_user", default=None)
    ap.add_argument("--dataset-slug", dest="dataset_slug", default="nguyntrnminhtm/gcd-data")
    ap.add_argument("--extra-datasets", dest="extra_datasets", default=None,
                    help="comma list, e.g. a dataset holding dinov2_vitb14_reg4_pretrain.pth")
    ap.add_argument("--private", action="store_true", help="push kernel as private (default: public)")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    a = ap.parse_args()

    ds = map_dataset_name(a.dataset_name)
    if a.imb_ratio is not None and ds not in IMB_SPLIT_DIR and ds not in FIXED_LT_DATASETS:
        ap.error(f"--imb-ratio not wired for {ds} in this repo (only {sorted(set(IMB_SPLIT_DIR) | FIXED_LT_DATASETS)})")
    variant = a.config + ("_dg" if a.aux_detach_global else "") + ("_dp" if a.aux_detach_patches else "") \
        + ("_v1" if a.backbone == "dino_v1" else "")
    split_tag = f"_imb{a.imb_ratio}" if a.imb_ratio is not None else ("_lt" if ds in FIXED_LT_DATASETS else "_ssb")
    run_name = f"selex_{ds}_{variant}{split_tag}_s{a.seed}" + (f"_{a.exp_name_suffix}" if a.exp_name_suffix else "")
    slug = run_name.lower().replace("_", "-")
    user = a.kaggle_user or _get_active_kaggle_username()

    runner_args = ["kaggle_run_selex.py", "--dataset-name", ds, "--config", a.config, "--seed", str(a.seed),
                   "--backbone", a.backbone, "--num-workers", str(a.num_workers),
                   "--test-eval-interval", str(a.test_eval_interval), "--save-freq", str(a.save_freq),
                   "--fp16" if a.fp16 else "--no-fp16",
                   "--final-kmeans-seeds", a.final_kmeans_seeds, "--run-name", run_name]
    if a.imb_ratio is not None:
        runner_args += ["--imb-ratio", str(a.imb_ratio)]
    if a.epochs is not None:
        runner_args += ["--epochs", str(a.epochs)]
    for flag, on in (("--aux-detach-global", a.aux_detach_global), ("--aux-detach-patches", a.aux_detach_patches)):
        if on:
            runner_args.append(flag)
    if a.extra_args:
        runner_args += ["--extra-args", a.extra_args]

    print("[dry-run validation] runner builds the exact contrastive_training.py command:")
    v = subprocess.run([sys.executable, str(REPO / "kaggle_run_selex.py"), *runner_args[1:], "--dry-run"],
                       cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(((v.stdout or "") + (v.stderr or "")).strip())
    if v.returncode != 0:
        print("\n[ERROR] runner validation failed — not pushing.")
        sys.exit(1)

    staging = REPO / "build_kaggle_kernel"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    b64 = build_bundle_b64(ds, a.imb_ratio)
    if len(b64) > 900_000:
        print(f"[WARN] bundle is {len(b64)} chars — close to Kaggle's script size limit")

    script = f'''# Self-contained SelEx (+ProtoTail) runner for Kaggle GPU ({run_name})
import base64, io, os, subprocess, sys, zipfile
BUNDLE_B64 = """{b64}"""
target = os.getcwd()
with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64.encode("ascii")))) as z:
    z.extractall(target)
print("[Kaggle Bootstrap] unpacked:", sorted(os.listdir(target)), flush=True)
cmd = [sys.executable] + {json.dumps(runner_args)}
print("[Kaggle Bootstrap] launching:", " ".join(cmd), flush=True)
sys.exit(subprocess.run(cmd).returncode)
'''
    (staging / "run_script.py").write_text(script, encoding="utf-8")

    sources = []
    for s in (a.dataset_slug or "").split(",") + (a.extra_datasets or "").split(","):
        s = s.strip()
        if s and s not in sources:
            sources.append(s)
    if ds == "imagenet_100":
        for slug_in in reversed(["minhtmnguyntrn/imagenet100-cmc"]):
            if slug_in in sources:
                sources.remove(slug_in)
            sources.insert(0, slug_in)
    meta = {"id": f"{user}/{slug}", "title": run_name[:50], "code_file": "run_script.py",
            "language": "python", "kernel_type": "script", "is_private": "true" if a.private else "false",
            "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
            "dataset_sources": sources, "competition_sources": [], "kernel_sources": []}
    (staging / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=" * 65)
    split_desc = ('imb' + str(a.imb_ratio) if a.imb_ratio is not None
                  else ('fixed LT' if ds in FIXED_LT_DATASETS else 'balanced SSB'))
    print(f"Kernel   : {user}/{slug}\nRun      : {run_name}\nDataset  : {ds} ({split_desc})\n"
          f"Config   : {a.config} {CONFIG_MAPPING[a.config]}\nSources  : {sources}\nStaging  : {staging}")
    print("=" * 65)
    if a.dry_run:
        print("[DRY RUN] kernel built, not pushed.")
        return

    push = ["kaggle", "kernels", "push", "-p", str(staging)]
    r = subprocess.run(push, capture_output=True, text=True)
    out = (r.stdout or "") + (r.stderr or "")
    print(out.strip())
    if r.returncode != 0 and ("409" in out or "already in use" in out.lower()):
        suffix = str(int(time.time()))[-4:]
        meta["id"] = f"{user}/{slug}-{suffix}"
        meta["title"] = f"{run_name[:44]} {suffix}"
        (staging / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = subprocess.run(push, capture_output=True, text=True)
        out = (r.stdout or "") + (r.stderr or "")
        print(out.strip())
    if r.returncode == 0 and "kernel push error" not in out.lower():
        print(f"\nPUSHED. Status : kaggle kernels status {meta['id']}\n"
              f"        Output : kaggle kernels output {meta['id']} -p ./kaggle_out/{run_name}")
    else:
        print("\nPUSH FAILED — see the message above (credentials, GPU quota, slug).")
        sys.exit(1)


if __name__ == "__main__":
    main()
