"""Launch a verified QLoRA pilot or its reviewed continuation from a load report."""
import argparse
import json
import math
from pathlib import Path

from epoch_bleurt import commits
from epochs import digest
from full_data import VAL
from qlora_load import OUTPUT, make_recipe
from qlora_stage import stage_folder, run_stage, verified_parent, specification
from train_full import config_hash
from train_pilot import Settings
from train_vocab import prepare_vocab


def check_report(report, ref):
    if (report.get("synthetic") is not True or report.get("complete") is not True
            or report["parent_sha256"] != ref["sha256"] or not report.get("restore_verified")
            or report["step"] != report["windows"] or report["step"] < 10
            or report["count"] != 8 or report["pairs"] < report["step"]
            or report["rollouts"] < 1 or report["replay_error"] != 0
            or len(report["seconds_per_update"]) != report["step"]
            or not all(math.isfinite(v) and v>0 for v in report["seconds_per_update"])
            or not math.isfinite(report["warm_mean"]) or report["warm_mean"]<=0):
        raise ValueError("Load report incomplete, stale or failed")
    recipe = make_recipe(report["variant"],lr=report["recipe"]["lr"])
    if (not recipe.targeted or report["targeted"]["temporal"]<1
            or report["targeted"]["proposals"]<1):
        raise ValueError("Load test did not cover the requested refinement targets")
    return recipe


def verified_recipe(path, full):
    if path.resolve().parent != OUTPUT.resolve() or not path.name.endswith(".json"):
        raise ValueError("Expected a local synthetic QLoRA load report")
    ref,parent,interface,_,_ = verified_parent()
    report = json.loads(path.read_bytes())
    pilot = check_report(report,ref)
    import vision_features as vf
    cfg = Settings(lr=pilot.lr,kernel_profile="fused",preload=True,gpu_lookup=not pilot.cache_rows,
                   resident_blocks=pilot.resident,mtp_mode="off")
    spec = specification(pilot,cfg,vf.signature(),prepare_vocab(),ref,parent,interface)
    folder = stage_folder(pilot,ref["sha256"])
    if spec["recipe"] != report["recipe"] or config_hash(spec) != report["signature"]:
        raise ValueError("Recheck load after a change in code, model, recipe or data")
    if full:
        rows = commits(folder)
        if len(rows)!=1:
            raise ValueError("Missing validated 200-update pilot")
        epoch,signature,name,sha,raw = rows[0]
        values = json.loads(raw)
        if (epoch!=1 or signature!=report["signature"] or Path(name).name!=name
                or digest(folder/name)!=sha or values["step"]!=200 or values["train_clips"]!=3200
                or not all(math.isfinite(values[k]) for k in ("chrf","bleu","val_loss","train_loss"))
                or {k:v["count"] for k,v in values["domains"].items()}!=VAL):
            raise ValueError("Incomplete or inconsistent pilot")
    recipe = make_recipe(report["variant"],lr=pilot.lr,pilot=not full)
    return recipe,stage_folder(recipe,ref["sha256"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report",type=Path)
    parser.add_argument("--full",action="store_true",help="Start a fresh run only after pilot review")
    args = parser.parse_args()
    path = args.report.resolve()
    recipe, _ = verified_recipe(path,args.full)
    run_stage(recipe)


if __name__ == "__main__":
    from train_launch import run_with_recovery
    run_with_recovery(main)
