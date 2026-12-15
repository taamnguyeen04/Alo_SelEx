"""Tests for kaggle_push.py / kaggle_run_selex.py (no Kaggle account needed)."""
import base64
import io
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
])
def test_push_dry_run_builds_valid_kernel(args, tmp_path):
    r = _push(*args)
    assert r.returncode == 0, r.stdout + r.stderr
    script = (REPO / "build_kaggle_kernel" / "run_script.py").read_text(encoding="utf-8")
    assert len(script) < 1_000_000
    b64 = re.search(r'BUNDLE_B64 = """(.*?)"""', script, re.S).group(1)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64))) as z:
        names = set(z.namelist())
        z.extractall(tmp_path)
    for f in ("kaggle_run_selex.py", "config.py", "methods/contrastive_training/contrastive_training.py",
              "methods/clustering/k_means.py", "methods/clustering/faster_mix_k_means_pytorch.py",
              "models/vision_transformer2.py", "prototail/selex_plugin.py", "prototail/pseudo.py",
              "data/get_datasets.py", "data/ssb_splits/cub_osr_splits.pkl", "project_utils/cluster_and_log_utils.py"):
        assert f in names, f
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
    ["--dataset-name", "imagenet100", "--config", "Base"],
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
