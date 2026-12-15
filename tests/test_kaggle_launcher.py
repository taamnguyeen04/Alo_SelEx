"""Tests for kaggle_push.py / kaggle_run_selex.py (no Kaggle account needed)."""
import base64
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import kaggle_run_selex as R  # noqa: E402


def _push(*args):
    return subprocess.run([sys.executable, str(REPO / "kaggle_push.py"), *args, "--dry-run",
                           "--kaggle-user", "tester"], cwd=str(REPO), capture_output=True, text=True)


@pytest.mark.parametrize("args", [
    ["--dataset-name", "cub", "--imb-ratio", "10", "--config", "Base"],
    ["--dataset-name", "cub", "--imb-ratio", "10", "--config", "Full"],
    ["--dataset-name", "cars", "--imb-ratio", "10", "--config", "Prototype_Tailaware", "--aux-detach-global"],
    ["--dataset-name", "aircraft", "--config", "XCE", "--backbone", "dino_v1"],
    ["--dataset-name", "imagenet100", "--config", "Full"],
    ["--dataset-name", "imagenet_100", "--imb-ratio", "100", "--config", "Base"],
])
def test_push_dry_run_builds_valid_kernel(args, tmp_path):
    r = _push(*args)
    assert r.returncode == 0, r.stdout + r.stderr
    script = (REPO / "build_kaggle_kernel" / "run_script.py").read_text(encoding="utf-8")
    meta = json.loads((REPO / "build_kaggle_kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["is_private"] == "false"
    assert len(script) < 1_000_000
    b64 = re.search(r'BUNDLE_B64 = """(.*?)"""', script, re.S).group(1)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64))) as z:
        names = set(z.namelist())
        z.extractall(tmp_path)
    for f in ("kaggle_run_selex.py", "config.py", "methods/contrastive_training/contrastive_training.py",
              "methods/clustering/k_means.py", "methods/clustering/faster_mix_k_means_pytorch.py",
              "models/vision_transformer2.py", "prototail/selex_plugin.py", "prototail/pseudo.py",
              "data/get_datasets.py", "data/LT_dataset.py", "data/ssb_splits/cub_osr_splits.pkl",
              "project_utils/cluster_and_log_utils.py"):
        assert f in names, f
    is_in100 = any("imagenet" in a for a in args)
    if is_in100:
        assert "splits/imagenet100/imageNet_100_LT_train_cmc.txt" in names
        assert "splits/imagenet100/ImageNet_100_test_cmc.txt" in names
        assert "minhtmnguyntrn/imagenet100-cmc" in meta["dataset_sources"]
        assert not any(n.startswith("data_uq_idxs_bacon/") for n in names)
    else:
        assert ("--imb-ratio" in args) == any(n.startswith("data_uq_idxs_bacon/") for n in names)
    runner = re.search(r"cmd = \[sys.executable\] \+ (\[.*\])", script).group(1).strip("[]").replace('"', "").split(", ")
    v = subprocess.run([sys.executable, str(tmp_path / runner[0]), *runner[1:], "--dry-run"],
                       cwd=str(tmp_path), capture_output=True, text=True)
    assert v.returncode == 0, v.stdout + v.stderr
    assert "--exact_log_dir True" in v.stdout and "contrastive_training.py" in v.stdout


@pytest.mark.parametrize("args", [
    ["--dataset-name", "cifar100", "--imb-ratio", "20", "--config", "Base"],
    ["--dataset-name", "cub", "--imb-ratio", "7", "--config", "Base"],
    ["--dataset-name", "cub", "--config", "Base", "--aux-detach-global"],
    ["--dataset-name", "unknown_dataset", "--config", "Base"],
])
def test_push_refuses_bad_requests(args):
    assert _push(*args).returncode != 0


def _touch(p, text=""):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_finders_and_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "SHIM", tmp_path / "shim")
    inp = tmp_path / "input"
    for f in ("images.txt", "image_class_labels.txt", "train_test_split.txt"):
        _touch(inp / "gcd-data" / "cub" / "CUB" / f)
    (inp / "gcd-data" / "cub" / "CUB" / "images").mkdir()
    _touch(inp / "w" / "dinov2_vitb14_reg4_pretrain.pth")
    _touch(inp / "cars" / "anno_train.csv")
    _touch(inp / "cars" / "anno_test.csv")
    (inp / "cars" / "car_data" / "car_data" / "train").mkdir(parents=True)
    dirs, files = R.scan_roots([inp])
    assert (R.locate_cub(dirs, files) / "CUB_200_2011" / "images.txt").is_file()
    assert R.locate_scars(dirs, files) == inp / "cars"
    var, path = R.ensure_weights("dinov2_reg4", files)
    assert var == "SELEX_DINOV2_PATH" and path.name == "dinov2_vitb14_reg4_pretrain.pth"


def test_imagenet100_unify_and_split_loader(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "WORK", tmp_path / "working")
    monkeypatch.setattr(R, "SHIM", tmp_path / "shim")
    inp = tmp_path / "input"
    # Distractor cars train dir (must NOT be unified into ImageNet-100)
    _touch(inp / "gcd-data" / "cars" / "car_data" / "train" / "Ford_Model" / "001.jpg")
    # Multi-part ImageNet-100-CMC layout
    _touch(inp / "imagenet100-cmc" / "imagenet100_cmc_train_part01" / "train" / "n02869837" / "n02869837_000000.jpg")
    _touch(inp / "imagenet100-cmc" / "imagenet100_cmc_train_part02" / "train" / "n01440764" / "n01440764_000000.jpg")
    _touch(inp / "imagenet100-cmc" / "imagenet100_cmc_val_part01" / "val" / "n02869837" / "n02869837_000000.jpg")
    _touch(inp / "imagenet100-cmc" / "imagenet100_cmc_val_part02" / "val" / "n01440764" / "n01440764_000000.jpg")
    dirs, files = R.scan_roots([inp])
    unified = R.locate_imagenet100(dirs, files)
    assert unified is not None
    assert (unified / "train" / "n02869837" / "n02869837_000000.jpg").is_file()
    assert (unified / "train" / "n01440764" / "n01440764_000000.jpg").is_file()
    assert (unified / "val" / "n02869837" / "n02869837_000000.jpg").is_file()
    assert (unified / "val" / "n01440764" / "n01440764_000000.jpg").is_file()
    assert not (unified / "train" / "Ford_Model").exists()

    # Verify BaCon split protocol parity (12,205 LT train, 5,000 test, 50/50 known/novel, seed=416)
    import numpy as np
    from data.imagenet import get_imagenet_100_datasets
    monkeypatch.setenv("SELEX_IMAGENET_ROOT", str(unified))
    np.random.seed(12345)
    before = np.random.rand()
    np.random.seed(12345)
    ds = get_imagenet_100_datasets(None, None, train_classes=range(50), prop_train_labels=0.5)
    after = np.random.rand()
    assert before == after, "get_imagenet_100_datasets must preserve caller RNG state"
    lab, unl, test = ds["train_labelled"], ds["train_unlabelled"], ds["test"]
    assert len(lab) + len(unl) == 12205
    assert len(test) == 5000
    assert set(lab.targets) == set(range(50))
    assert set(unl.targets) == set(range(100))
    assert len(set(lab.uq_idxs.tolist()) & set(unl.uq_idxs.tolist())) == 0
    assert hasattr(unl, "uq_idxs") and hasattr(unl, "transform")
