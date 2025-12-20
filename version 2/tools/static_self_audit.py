import argparse
import datetime
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def list_py_files(root: str) -> List[str]:
    res = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith(".py"):
                res.append(os.path.join(dirpath, fn))
    return res


def find_lines(path: str, patterns: List[str]) -> List[Tuple[int, str]]:
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f, 1):
                if any(p in line for p in patterns):
                    out.append((idx, line.rstrip("\n")))
    except Exception:
        pass
    return out


def yaml_get(cfg: Dict, path: str):
    cur = cfg
    for key in path.split("."):
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return None
    return cur


def config_checks(cfg: Dict) -> List[Tuple[str, str]]:
    required = [
        "data.crop_size",
        "data.class_aware_sampling.enabled",
        "data.class_aware_sampling.oversample_prob",
        "data.class_aware_sampling.min_rare_fraction",
        "data.class_aware_sampling.max_tries",
        "data.class_aware_sampling.rare_class_ids",
        "data.class_aware_sampling.ignore_index",
        "data.use_imagenet_norm",
        "data.nsst_channel_mode",
        "data.nsst_channels",
        "training.ignore_index",
        "training.loss.name",
        "training.loss.class_weighting",
        "training.loss.ce_weight",
        "training.loss.dice_weight",
        "training.optimizer",
        "training.base_lr",
        "training.weight_decay",
        "training.backbone_lr_mult",
        "training.max_iters",
        "training.warmup_iters",
        "training.poly_power",
        "training.min_lr",
        "training.ema.enabled",
        "training.ema.decay",
        "training.ema.start_iter",
    ]
    results = []
    for path in required:
        val = yaml_get(cfg, path)
        if val is None:
            results.append(("FAIL", f"Missing config key: {path}"))
        else:
            results.append(("PASS", f"{path} = {val}"))
    # optimizer must be adamw
    opt = yaml_get(cfg, "training.optimizer")
    if opt and str(opt).lower() != "adamw":
        results.append(("FAIL", f"training.optimizer should be adamw, found {opt}"))
    return results


def grep_any(files: List[str], patterns: List[str]) -> List[Tuple[str, int, str]]:
    matches = []
    for path in files:
        for ln, line in find_lines(path, patterns):
            matches.append((path, ln, line))
    return matches


def check_augmentations(files: List[str]) -> Tuple[str, List[str]]:
    notes = []
    aug_files = [f for f in files if "augmentations.py" in f]
    if not aug_files:
        return "WARN", ["augmentations.py not found"]
    content = read_text(aug_files[0])
    pass_req = ("mask_interpolation" in content or "INTER_NEAREST" in content) and '"nsst": "image"' in content
    forbidden = re.findall(r"A\.Resize\(.*interpolation=0", content)
    if forbidden:
        return "FAIL", [f"Found interpolation=0: {forbidden[:2]}"]
    if pass_req:
        samples = [f"{p}:{ln}:{line}" for p, ln, line in grep_any(aug_files, ["mask_interpolation", "INTER_NEAREST", "additional_targets"])]
        return "PASS", samples[:3]
    return "WARN", ["mask interpolation patterns not clearly found"]


def check_mask_remap(files: List[str]) -> Tuple[str, List[str]]:
    ds_files = [f for f in files if "dataset.py" in f]
    if not ds_files:
        return "WARN", ["dataset.py not found"]
    text = read_text(ds_files[0])
    if "np.clip" in text:
        return "FAIL", ["Found np.clip in dataset.py (mask)"]
    has_ignore = "ignore_index" in text and "remap" in text
    has_validator = "validate" in text or "_validate_mask_values" in text
    lines = grep_any(ds_files, ["ignore_index", "remap", "validate"])
    status = "PASS" if has_ignore and has_validator else "WARN"
    return status, [f"{p}:{ln}:{line}" for p, ln, line in lines[:4]]


def check_nsst_channel(files: List[str]) -> Tuple[str, List[str]]:
    ds_files = [f for f in files if "dataset.py" in f]
    text = read_text(ds_files[0]) if ds_files else ""
    if "nsst_channel_indices" in text or "nsst_channel_mode" in text:
        lines = grep_any(ds_files, ["nsst_channel_indices", "nsst_channel_mode"])
        # check forbidden hardcoded ==27
        if "== 27" in text or "shape[0] == 27" in text or "shape[2] == 27" in text:
            return "FAIL", ["Found hardcoded 27-channel assertions"]
        return "PASS", [f"{p}:{ln}:{line}" for p, ln, line in lines[:4]]
    return "WARN", ["No nsst channel reduction patterns found"]


def check_class_aware(files: List[str]) -> Tuple[str, List[str]]:
    ds_files = [f for f in files if "dataset.py" in f]
    text = read_text(ds_files[0]) if ds_files else ""
    patterns = ["oversample_prob", "min_rare_fraction", "max_tries", "rare_class_ids"]
    if all(p in text for p in patterns):
        lines = grep_any(ds_files, patterns + ["rare"])
        return "PASS", [f"{p}:{ln}:{line}" for p, ln, line in lines[:6]]
    return "WARN", ["Class-aware sampling patterns not all found"]


def check_loss(files: List[str]) -> Tuple[str, List[str]]:
    loss_files = [f for f in files if "seg_loss" in f or "losses.py" in f]
    if not loss_files:
        return "WARN", ["loss files not found"]
    text = "\n".join(read_text(f) for f in loss_files)
    has_dice = "DiceLoss" in text
    has_ignore = "ignore_index" in text and "DiceLoss" in text
    has_combo = "SegmentationLoss" in text or "combined" in text
    has_weights = "class_weight" in text or "class_weights" in text
    lines = grep_any(loss_files, ["DiceLoss", "ignore_index", "class_weight", "SegmentationLoss"])
    status = "PASS" if has_dice and has_ignore and has_combo and has_weights else "WARN"
    return status, [f"{p}:{ln}:{line}" for p, ln, line in lines[:6]]


def check_optimizer(files: List[str]) -> Tuple[str, List[str]]:
    train_files = [f for f in files if os.path.basename(f) == "train.py"]
    text = read_text(train_files[0]) if train_files else ""
    has_adamw = "AdamW" in text
    has_mult = "backbone_lr_mult" in text
    has_groups = "param_groups" in text and "backbone" in text and "head" in text
    if has_adamw and has_mult and has_groups:
        lines = grep_any(train_files, ["AdamW", "backbone_lr_mult", "param_groups"])
        return "PASS", [f"{p}:{ln}:{line}" for p, ln, line in lines[:6]]
    return "FAIL", ["AdamW/param groups patterns missing"]


def check_scheduler(files: List[str]) -> Tuple[str, List[str]]:
    train_files = [f for f in files if os.path.basename(f) == "train.py"]
    text = read_text(train_files[0]) if train_files else ""
    if all(k in text for k in ["warmup_iters", "poly_power", "min_lr"]) and "scheduler" in text:
        lines = grep_any(train_files, ["warmup_iters", "poly_power", "min_lr", "scheduler.step"])
        return "PASS", [f"{p}:{ln}:{line}" for p, ln, line in lines[:6]]
    return "WARN", ["Scheduler patterns not fully detected"]


def check_ema(files: List[str]) -> Tuple[str, List[str]]:
    ema_files = [f for f in files if "ema.py" in f or "EMA" in f]
    text = "\n".join(read_text(f) for f in ema_files) if ema_files else ""
    train_files = [f for f in files if os.path.basename(f) == "train.py"]
    train_text = read_text(train_files[0]) if train_files else ""
    if "ModelEMA" in text and "ema.update" in train_text and ("apply_to" in text or "restore" in text):
        lines = []
        lines += grep_any(ema_files, ["ModelEMA", "update", "apply_to", "restore"])
        lines += grep_any(train_files, ["ModelEMA", "ema.update", "ema.apply", "ema.restore"])
        return "PASS", [f"{p}:{ln}:{line}" for p, ln, line in lines[:6]]
    return "WARN", ["EMA patterns incomplete"]


def main():
    parser = argparse.ArgumentParser(description="Static self-audit (no imports/run).")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--out", type=str, default="outputs/static_audit_report.md")
    args = parser.parse_args()

    if yaml is None:
        print("FAIL: PyYAML not installed.", file=sys.stderr)
        sys.exit(1)

    report_lines = []
    status_overall = "PASS"

    # Read config
    try:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except Exception as e:
        print(f"FAIL: Could not read config {args.config}: {e}", file=sys.stderr)
        sys.exit(1)

    config_results = config_checks(cfg)

    # Repo walk
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    py_files = list_py_files(repo_root)

    # Checks
    checks = {
        "Augmentation interpolation fix": check_augmentations(py_files),
        "Ignore/mask mapping fix": check_mask_remap(py_files),
        "NSST channel reduction": check_nsst_channel(py_files),
        "Class-aware crop sampling": check_class_aware(py_files),
        "Loss (Weighted CE + Dice)": check_loss(py_files),
        "AdamW + param groups": check_optimizer(py_files),
        "Warmup + poly schedule + min_lr": check_scheduler(py_files),
        "EMA present and wired": check_ema(py_files),
    }

    # Determine branch
    branch = "unknown"
    head_path = os.path.join(repo_root, ".git", "HEAD")
    if os.path.exists(head_path):
        with open(head_path, "r", encoding="utf-8") as f:
            ref = f.read().strip()
        if ref.startswith("ref:"):
            ref_path = ref.split(" ", 1)[1]
            branch = os.path.basename(ref_path)
        else:
            branch = ref[:8]

    ts = datetime.datetime.now().isoformat()
    report_lines.append(f"# Static Audit Report")
    report_lines.append(f"- Branch: {branch}")
    report_lines.append(f"- Timestamp: {ts}")
    report_lines.append("")
    report_lines.append("## Config checks")
    for status, msg in config_results:
        if status == "FAIL":
            status_overall = "FAIL"
        report_lines.append(f"- {status}: {msg}")

    report_lines.append("")
    report_lines.append("## Code checks")
    for title, (status, evidence) in checks.items():
        if status == "FAIL":
            status_overall = "FAIL"
        report_lines.append(f"- {title}: **{status}**")
        for ev in evidence:
            report_lines.append(f"    - {ev}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"Wrote audit report to {args.out}")
    if status_overall == "FAIL":
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
