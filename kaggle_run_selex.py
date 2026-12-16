"""Kaggle-side runner for SelEx (+ProtoTail) (selex-prototail-v1).

Same role as BaCon's kaggle_run_bacon.py / Alo_SimGCD's kaggle_run_simgcd.py:
  1. locate the dataset under /kaggle/input and export the SELEX_*_ROOT env
     vars read by config.py (symlink shim when the layout differs);
  2. find the backbone weights (.pth) under /kaggle/input, else download the
     official file (Internet ON) into /kaggle/working/pretrained;
  3. pip-guard kmeans_pytorch (GitHub commit used by SelEx) + numba;
  4. build ONE command for methods/contrastive_training/contrastive_training.py
     with SelEx's per-dataset recipe (config.py) + the config mapping below,
     validate every flag, run it with cwd = methods/contrastive_training.

Local check:  python kaggle_run_selex.py --dataset-name cub --imb-ratio 10 --config Full --dry-run
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_DATASET_ALIASES = {
    "cub": "cub", "cub200": "cub",
    "car": "scars", "cars": "scars", "scars": "scars", "stanford_cars": "scars",
    "air": "aircraft", "aircraft": "aircraft", "fgvc_aircraft": "aircraft",
    "cifar100": "cifar100", "cifar-100": "cifar100",
    "cifar10": "cifar10", "cifar-10": "cifar10",
    "imagenet100": "imagenet_100", "imagenet_100": "imagenet_100",
    "imagenet-100": "imagenet_100", "imagenet": "imagenet_100",
    "herb": "herbarium_19", "herb19": "herbarium_19",
    "herbarium": "herbarium_19", "herbarium19": "herbarium_19",
    "herbarium-19": "herbarium_19", "herbarium_19": "herbarium_19",
}
IMB_SPLIT_DIR = {
    "cub": ("cub200_ssb_k100_imb{imb}", "cub200_k100_imb{imb}"),
    "scars": ("cars196_ssb_k98_imb{imb}", "cars196_k98_imb{imb}"),
    "aircraft": ("aircraft_ssb_k50_imb{imb}", "aircraft_k80_imb{imb}"),
}


def resolve_imb_split_dir(bundle_root, dataset_name, imb_ratio):
    tpls = IMB_SPLIT_DIR.get(dataset_name)
    if tpls is None:
        return None
    if isinstance(tpls, str):
        tpls = (tpls,)
    for tpl in tpls:
        cand = bundle_root / "data_uq_idxs_bacon" / tpl.format(imb=imb_ratio)
        if cand.is_dir():
            return cand
    return bundle_root / "data_uq_idxs_bacon" / tpls[0].format(imb=imb_ratio)
FIXED_LT_DATASETS = {"imagenet_100", "herbarium_19"}
ENV_VAR = {"cub": "SELEX_CUB_ROOT", "scars": "SELEX_SCARS_ROOT", "aircraft": "SELEX_AIRCRAFT_ROOT",
           "cifar100": "SELEX_CIFAR100_ROOT", "cifar10": "SELEX_CIFAR10_ROOT",
           "imagenet_100": "SELEX_IMAGENET_ROOT", "herbarium_19": "SELEX_HERBARIUM_ROOT"}
BACKBONES = {  # name -> (SELEX_DINO_V1, env var for the weight path, file name, official URL)
    "dinov2_reg4": ("0", "SELEX_DINOV2_PATH", "dinov2_vitb14_reg4_pretrain.pth",
                    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth"),
    "dino_v1": ("1", "SELEX_DINO_V1_PATH", "dino_vitbase16_pretrain.pth",
                "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth"),
}
KMEANS_PYTORCH = "kmeans_pytorch @ git+https://github.com/subhadarship/kmeans_pytorch@f7f36bd1cb4e3a761d73d584866d0a9c6b4d2805"

# SelEx flags are str2bool: every switch takes an explicit True.
_PSEUDO = ["--enable_pseudo_labeling", "True", "--pseudo_mode", "1", "--enable_novel_pseudo", "True"]
CONFIG_MAPPING = {
    "Base":                [],
    "XCE":                 ["--xce_weight", "0.5"],          # dose control: labelled CE on global evidence only
    "Pseudo":              _PSEUDO,
    "Prototype":           ["--use_parts", "True", "--ablate_adaptive_capacity", "True"],
    "Prototype_Tailaware": ["--use_parts", "True"],
    "Full_wo_Tail":        ["--use_parts", "True", "--ablate_adaptive_capacity", "True"] + _PSEUDO,
    "Full":                ["--use_parts", "True"] + _PSEUDO,
}


def map_dataset_name(name):
    key = name.strip().lower()
    if key not in _DATASET_ALIASES:
        raise SystemExit(f"[runner] dataset '{name}' not wired for Kaggle (choose from "
                         f"{sorted(set(_DATASET_ALIASES.values()))})")
    return _DATASET_ALIASES[key]


KAGGLE_INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
SHIM = WORK / "selex_data"
EXTRACT_DIR = WORK / "extracted"
_SCAN_DEPTH = 7


# ---------------------------------------------------------------------------
# /kaggle/input scan + finders
# ---------------------------------------------------------------------------
def scan_roots(roots):
    dirs, files = [], []
    for root in roots:
        if not root.is_dir():
            continue
        stack = [(root, 0)]
        while stack:
            d, depth = stack.pop()
            dirs.append(d)
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            n_files = 0
            for e in entries:
                if e.is_dir(follow_symlinks=False):
                    if depth < _SCAN_DEPTH:
                        stack.append((Path(e.path), depth + 1))
                elif e.is_file(follow_symlinks=False):
                    n_files += 1
                    if n_files <= 50 or not e.name.lower().endswith((".jpg", ".jpeg", ".png")):
                        files.append(Path(e.path))
    return dirs, files


def _shallowest(paths):
    return sorted(set(paths), key=lambda p: (len(p.parts), str(p)))


def _has_images(d, limit=20):
    try:
        for i, e in enumerate(os.scandir(d)):
            if e.is_file() and e.name.lower().endswith((".jpg", ".jpeg", ".png")):
                return True
            if i > limit:
                break
    except OSError:
        pass
    return False


def _link(target, link):
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        return
    link.symlink_to(target, target_is_directory=Path(target).is_dir())


def locate_cub(dirs, files):
    by_dir = {}
    for f in files:
        if f.name in ("images.txt", "image_class_labels.txt", "train_test_split.txt"):
            by_dir.setdefault(f.parent, set()).add(f.name)
    cands = [d for d, s in by_dir.items() if len(s) == 3 and (d / "images").is_dir()]
    if not cands:
        return None
    d = _shallowest(cands)[0]
    if d.name == "CUB_200_2011":
        return d.parent
    _link(d, SHIM / "cub" / "CUB_200_2011")       # loader joins root/CUB_200_2011/...
    return SHIM / "cub"


def locate_scars(dirs, files):
    # (a) official layout: <root>/devkit/*.mat + cars_train/ + cars_test/
    for d in _shallowest(dirs):
        if (d / "devkit" / "cars_train_annos.mat").is_file() and \
                (d / "devkit" / "cars_test_annos_withlabels.mat").is_file() and \
                (d / "cars_train").is_dir() and (d / "cars_test").is_dir():
            return d
    # (b) Kaggle repack: anno_{train,test}.csv + car_data/car_data/{train,test}
    for d in _shallowest(dirs):
        if (d / "anno_train.csv").is_file() and (d / "anno_test.csv").is_file() and \
                (d / "car_data" / "car_data" / "train").is_dir():
            return d
    # (c) official files scattered: build devkit/ + cars_train/ + cars_test/ shim
    mats = {f.name: f for f in files if f.name in ("cars_train_annos.mat", "cars_test_annos_withlabels.mat")}
    tr = [d for d in dirs if d.name == "cars_train" and _has_images(d)]
    te = [d for d in dirs if d.name == "cars_test" and _has_images(d)]
    if len(mats) == 2 and tr and te:
        root = SHIM / "scars"
        for name, f in mats.items():
            _link(f, root / "devkit" / name)
        _link(_shallowest(tr)[0], root / "cars_train")
        _link(_shallowest(te)[0], root / "cars_test")
        return root
    return None


def locate_aircraft(dirs, files):
    for d in _shallowest(dirs):
        if d.name == "fgvc-aircraft-2013b" and (d / "data" / "images_variant_trainval.txt").is_file():
            return d
    for f in files:
        if f.name == "images_variant_trainval.txt" and f.parent.name == "data":
            return f.parent.parent
    return None


def locate_cifar(folder):
    def _f(dirs, files):
        for d in _shallowest(dirs):
            if d.name == folder:
                return d.parent                 # torchvision root = parent of cifar-*-python
        return None
    return _f


_SYNSET_RE = re.compile(r"^n\d{8}$")


def _link_dir_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        return False
    try:
        os.symlink(src, dst, target_is_directory=True)
        return True
    except OSError:
        shutil.copytree(src, dst)
        return True


def _link_file_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        return
    try:
        os.symlink(src, dst, target_is_directory=False)
    except OSError:
        shutil.copy2(src, dst)


def locate_imagenet100(dirs, files):
    """Unify ImageNet-100-CMC parts (train_part01..05, val_part01..05) or a pre-unified
    ImageNet-100 root into WORK/data/imagenet100/{train,val}/<synset> via symlinks."""
    unified_dir = (WORK / "data" / "imagenet100") if WORK.is_dir() else (SHIM / "imagenet100")
    unified_train = unified_dir / "train"
    unified_val = unified_dir / "val"
    unified_resolved = unified_dir.resolve() if unified_dir.exists() else unified_dir

    for d in _shallowest(dirs):
        try:
            d_res = d.resolve()
            if d_res == unified_resolved or unified_resolved in d_res.parents:
                continue
        except OSError:
            continue
        low = d.name.lower()
        target_sub = None
        if low == "train":
            target_sub = unified_train
        elif low == "val":
            target_sub = unified_val
        elif "train" in low and not (d / "train").is_dir():
            target_sub = unified_train
        elif "val" in low and not (d / "val").is_dir():
            target_sub = unified_val
        if target_sub is None:
            continue
        try:
            children = list(d.iterdir())
        except OSError:
            continue
        for syn_dir in children:
            if syn_dir.is_dir() and _SYNSET_RE.match(syn_dir.name):
                _link_dir_or_copy(syn_dir, target_sub / syn_dir.name)

    for f in files:
        if f.name in ("imageNet_100_LT_train_cmc.txt", "ImageNet_100_test_cmc.txt",
                      "imageNet_100_LT_train.txt", "ImageNet_100_test.txt"):
            _link_file_or_copy(f, unified_dir / f.name)

    n_tr = sum(1 for p in unified_train.iterdir() if p.is_dir() and _SYNSET_RE.match(p.name)) if unified_train.is_dir() else 0
    n_va = sum(1 for p in unified_val.iterdir() if p.is_dir() and _SYNSET_RE.match(p.name)) if unified_val.is_dir() else 0
    if n_tr > 0 and n_va > 0:
        print(f"[data-locate] unified ImageNet-100 at {unified_dir} (train={n_tr} classes, val={n_va} classes)",
              flush=True)
        return unified_dir
    return None


def locate_herbarium19(dirs, files):
    for d in _shallowest(dirs):
        for sub in (d / "small-train" / "small-train", d / "small-train", d / "train" / "train", d / "train", d):
            if not sub.is_dir():
                continue
            try:
                n_cls = sum(1 for c in sub.iterdir() if c.is_dir())
            except OSError:
                continue
            if n_cls == 683:
                return d
    return None


FINDERS = {"cub": locate_cub, "scars": locate_scars, "aircraft": locate_aircraft,
           "cifar100": locate_cifar("cifar-100-python"), "cifar10": locate_cifar("cifar-10-batches-py"),
           "imagenet_100": locate_imagenet100, "herbarium_19": locate_herbarium19}
_HINTS = {"cub": ("cub", "bird"), "scars": ("car",), "aircraft": ("aircraft", "fgvc"),
          "cifar100": ("cifar",), "cifar10": ("cifar",),
          "imagenet_100": ("imagenet", "cmc"), "herbarium_19": ("herb",)}


def maybe_extract_archives(dataset, files):
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    done = False
    for f in files:
        low = f.name.lower()
        if not low.endswith((".zip", ".tar", ".tar.gz", ".tgz")):
            continue
        if not any(t in low for t in _HINTS.get(dataset, ())):
            continue
        out = EXTRACT_DIR / f.name.split(".")[0]
        if out.exists():
            done = True
            continue
        print(f"[data-locate] extracting {f} -> {out}", flush=True)
        try:
            out.mkdir(parents=True, exist_ok=True)
            if low.endswith(".zip"):
                with zipfile.ZipFile(f) as z:
                    z.extractall(out)
            else:
                with tarfile.open(f, "r:gz" if low.endswith(("gz", "tgz")) else "r:") as t:
                    t.extractall(out)
            done = True
        except Exception as e:  # noqa: BLE001
            print(f"[data-locate] extraction failed for {f}: {e}", flush=True)
    return EXTRACT_DIR if done else None


def find_weights(files, fname):
    hits = [f for f in files if f.name == fname]
    return _shallowest(hits)[0] if hits else None


def ensure_weights(backbone, files):
    _, env_var, fname, url = BACKBONES[backbone]
    found = find_weights(files, fname)
    if found is not None:
        return env_var, found
    dst = WORK / "pretrained" / fname
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"[weights] {fname} not in /kaggle/input -> downloading {url}", flush=True)
        import torch
        torch.hub.download_url_to_file(url, str(dst), progress=False)
    return env_var, dst


def known_train_flags(bundle_root):
    text = (bundle_root / "methods" / "contrastive_training" / "contrastive_training.py").read_text(encoding="utf-8")
    return set(re.findall(r"add_argument\('([^']+)'", text))


def build_command(a):
    cmd = [sys.executable, "contrastive_training.py",
           "--dataset_name", a.dataset_name,
           "--seed", str(a.seed),
           "--num_workers", str(a.num_workers),
           "--test_eval_interval", str(a.test_eval_interval),
           "--save_freq", str(a.save_freq),
           "--fp16", "True" if a.fp16 else "False",
           "--exp_root", a.exp_root,
           "--exp_name", a.run_name,
           "--exact_log_dir", "True",
           "--final_kmeans_seeds", a.final_kmeans_seeds]
    if a.imb_ratio is not None:
        cmd += ["--imb_ratio", str(a.imb_ratio)]
    if a.epochs is not None:
        cmd += ["--epochs", str(a.epochs)]
    cmd += CONFIG_MAPPING[a.config]
    if a.aux_detach_global:
        cmd += ["--aux_detach_global", "True"]
    if a.aux_detach_patches:
        cmd += ["--aux_detach_patches", "True"]
    if a.extra_args:
        cmd += a.extra_args.split()
    return cmd


def validate(cmd, bundle_root, a):
    known = known_train_flags(bundle_root)
    bad = [c for c in cmd if c.startswith("--") and c not in known]
    if bad:
        raise SystemExit(f"[runner] unknown contrastive_training.py flags: {bad}")
    if a.imb_ratio is not None and a.dataset_name not in FIXED_LT_DATASETS:
        split_dir = resolve_imb_split_dir(bundle_root, a.dataset_name, a.imb_ratio)
        if split_dir is None:
            raise SystemExit(f"[runner] --imb-ratio not wired for {a.dataset_name} (only cub, scars, aircraft, imagenet_100)")
        if not split_dir.is_dir():
            raise SystemExit(f"[runner] missing {split_dir} in the bundle")
    if a.dataset_name == "imagenet_100":
        splits_dir = bundle_root / "splits" / "imagenet100"
        if not (splits_dir / "imageNet_100_LT_train_cmc.txt").is_file() \
                and not (Path("/kaggle/input/imagenet100-cmc") / "imageNet_100_LT_train_cmc.txt").is_file():
            raise SystemExit("[runner] missing splits/imagenet100/imageNet_100_LT_train_cmc.txt in bundle or /kaggle/input")
    if (a.aux_detach_global or a.aux_detach_patches) and "--use_parts" not in cmd:
        raise SystemExit("[runner] --aux-detach-* needs a parts config (Prototype*/Full*)")


def main():
    p = argparse.ArgumentParser(description="Run SelEx (+ProtoTail) on Kaggle")
    p.add_argument("--dataset-name", dest="dataset_name", required=True)
    p.add_argument("--imb-ratio", dest="imb_ratio", type=int, default=None)
    p.add_argument("--config", choices=list(CONFIG_MAPPING), default="Base")
    p.add_argument("--backbone", choices=list(BACKBONES), default="dinov2_reg4")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=None, help="default: SelEx per-dataset value (config.py)")
    p.add_argument("--num-workers", dest="num_workers", type=int, default=2)
    p.add_argument("--test-eval-interval", dest="test_eval_interval", type=int, default=10,
                   help="Run intermediate test_kmeans every N epochs (+ last epoch). Zero training impact.")
    p.add_argument("--save-freq", dest="save_freq", type=int, default=10,
                   help="Save model + proj_head checkpoints every N epochs (+ last epoch).")
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                   help="Safe AMP FP16 (backbone+proj in fp16, all losses in fp32). Use --no-fp16 for pure fp32.")
    p.add_argument("--final-kmeans-seeds", dest="final_kmeans_seeds", default="0,1,2,3,4")
    p.add_argument("--aux-detach-global", dest="aux_detach_global", action="store_true")
    p.add_argument("--aux-detach-patches", dest="aux_detach_patches", action="store_true")
    p.add_argument("--extra-args", dest="extra_args", default="")
    p.add_argument("--run-name", dest="run_name", default="")
    p.add_argument("--exp-root", dest="exp_root", default="")
    p.add_argument("--dry-run", dest="dry_run", action="store_true")
    a = p.parse_args()

    a.dataset_name = map_dataset_name(a.dataset_name)
    bundle_root = Path(__file__).resolve().parent
    if not a.run_name:
        tag = f"_imb{a.imb_ratio}" if a.imb_ratio is not None else ("_lt" if a.dataset_name in FIXED_LT_DATASETS else "_ssb")
        a.run_name = f"selex_{a.dataset_name}_{a.config}{tag}_s{a.seed}"
    if not a.exp_root:
        a.exp_root = str((WORK if WORK.is_dir() else bundle_root) / "outputs")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["SELEX_DINO_V1"] = BACKBONES[a.backbone][0]
    if KAGGLE_INPUT.is_dir():
        try:
            import kmeans_pytorch  # noqa: F401
        except ImportError:
            print("[pip-guard] installing kmeans_pytorch (SelEx commit) + numba", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numba", KMEANS_PYTORCH], check=False)
        dirs, files = scan_roots([KAGGLE_INPUT])
        root = FINDERS[a.dataset_name](dirs, files)
        if root is None:
            extra = maybe_extract_archives(a.dataset_name, files)
            if extra is not None:
                dirs, files = scan_roots([KAGGLE_INPUT, extra])
                root = FINDERS[a.dataset_name](dirs, files)
        if root is None:
            print(f"[data-locate] ERROR: cannot find '{a.dataset_name}' under /kaggle/input. Tree:")
            for d in _shallowest(dirs)[:150]:
                print("   ", d)
            sys.exit(2)
        env[ENV_VAR[a.dataset_name]] = str(root)
        print(f"[data-locate] {ENV_VAR[a.dataset_name]}={root}")
        wvar, wpath = ensure_weights(a.backbone, files)
        env[wvar] = str(wpath)
        print(f"[weights] {wvar}={wpath}")

    cmd = build_command(a)
    validate(cmd, bundle_root, a)
    workdir = bundle_root / "methods" / "contrastive_training"
    print(f"[Kaggle Runner] run: {a.run_name} | backbone {a.backbone} (SELEX_DINO_V1={env['SELEX_DINO_V1']})")
    print(f"[Kaggle Runner] cwd: {workdir}\n[Kaggle Runner] command:\n  " + " ".join(cmd) + "\n", flush=True)
    if a.dry_run:
        print("[dry-run] command built and validated; not executing.")
        return
    rc = subprocess.run(cmd, env=env, cwd=str(workdir)).returncode
    fm = Path(a.exp_root) / "metric_learn_gcd" / "log" / a.run_name / "final_metrics.json"
    if fm.is_file():
        print("\n[Kaggle Runner] final_metrics.json:")
        print(json.dumps(json.load(open(fm)), indent=1)[:4000])
    else:
        print("\n[Kaggle Runner] no final_metrics.json (run crashed?) -> check the log above")
    sys.exit(rc)


if __name__ == "__main__":
    main()
