"""Build fixed benchmark panels in the isolated suite path. Never open ASL test data."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from storage_paths import PREPARED

BASE = PREPARED / "benchmarks"
SUITE = Path(__file__).resolve().parent / ".cache" / "eval-suite"
PANELS = BASE / "panels"


def rank(key):
    return hashlib.sha256(f"42|{key}".encode()).hexdigest()


def output(name, rows):
    PANELS.mkdir(exist_ok=True, parents=True)
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(name)
    path = PANELS / (name + ".json")
    data = json.dumps(rows, ensure_ascii=False, sort_keys=True, indent=1).encode()
    if path.exists() and data != path.read_bytes():
        raise ValueError(f"Existing panel changed: {name}")
    path.write_bytes(data)
    print(name, len(rows), hashlib.sha256(data).hexdigest()[:12], flush=True)


def table(name):
    import pyarrow.parquet as pq

    (path,) = (BASE / name).glob("*.parquet")
    meta = json.loads(path.with_suffix(".parquet.meta.json").read_text(encoding="utf8"))
    if hashlib.sha256(path.read_bytes()).hexdigest().lower() != meta["sha256"].lower():
        raise ValueError("Changed dataset file")
    return pq.read_table(path).to_pylist()


def text_panels():
    import importlib

    import jinja2
    import yaml

    tasks = SUITE / "lm_eval/tasks"
    arc = table("ai2_arc")
    template = jinja2.Template(
        yaml.safe_load((tasks / "arc/arc_easy.yaml").read_text())["doc_to_text"]
    )
    output(
        "arc",
        [
            dict(
                id=r["id"],
                question=template.render(**r),
                choices=r["choices"]["text"],
                gold=r["choices"]["label"].index(r["answerKey"]),
            )
            for r in arc
        ],
    )
    h = sorted(
        (dict(r, offset=i) for i, r in enumerate(table("hellaswag"))),
        key=lambda r: rank(r["offset"]),
    )[:256]
    process = importlib.import_module("lm_eval.tasks.hellaswag.utils").process_docs

    # Apply the harness transform to local rows without Arrow fingerprinting a Python closure.
    class LocalRows(list):
        def map(self, transform):
            return [dict(r, **transform(r)) for r in self]

    formatted = process(LocalRows(h))
    output(
        "hellaswag",
        [
            dict(id=str(r["offset"]), question=r["query"], choices=r["choices"], gold=r["gold"])
            for r in formatted
        ],
    )
    wiki = runpy.run_path(str(tasks / "wikitext/preprocess_wikitext.py"))
    output(
        "wikitext",
        [
            dict(
                id=str(i),
                text=wiki["wikitext_detokenizer"](r),
                words=wiki["process_results"](r, [0])["word_perplexity"][1],
                nbytes=len(r["page"].encode()),
            )
            for i, r in enumerate(table("wikitext_document_level"))
        ],
    )


def short_videos():
    import yaml

    temp = table("TempCompass")
    d = SUITE / "lmms_eval/tasks/tempcompass"
    post = yaml.safe_load((d / "_default_template_yaml").read_text())["lmms_eval_specific_kwargs"][
        "default"
    ]["post_prompt"]["multi-choice"]
    examples = []
    with zipfile.ZipFile(BASE / "TempCompass/tempcompass_videos.zip") as z:
        for dim in sorted({r["dim"] for r in temp}):
            used = set()
            for r in sorted(
                (r for r in temp if r["dim"] == dim),
                key=lambda r: rank(r["video_id"] + r["question"]),
            ):
                v = r["video_id"]
                if v in used:
                    continue
                info = z.getinfo(f"videos/{v}.mp4")
                examples.append(
                    dict(
                        id=dim + "_" + v,
                        video=v,
                        category=dim,
                        crc=info.CRC,
                        prompt=r["question"] + post,
                        gold=r["answer"][0],
                    )
                )
                used.add(v)
                if len(used) == 16:
                    break
    output("tempcompass", examples)
    vat = BASE / "VATEX"
    references = {
        r["videoID"]: r["enCap"]
        for r in json.loads((vat / "vatex_validation_v1.0.json").read_bytes())
    }
    panel = []
    for item in json.loads((vat / "vatex32.json").read_bytes()):
        path = vat / (item["id"] + ".mp4")
        if item["id"] != item["ref"][:11] or len(references[item["ref"]]) != 10:
            raise ValueError("Invalid VATEX ID")
        panel.append(
            dict(
                id=item["ref"],
                path=path.relative_to(BASE).as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                prompt="Describe the video in one short English sentence.",
                refs=references[item["ref"]],
            )
        )
    output("vatex", panel)


def hallucinations():
    folder = BASE / "VideoHallucer"
    jobs = {}
    panel = []
    for cat in (
        "object_relation",
        "temporal",
        "semantic_detail",
        "external_factual",
        "external_nonfactual",
    ):
        docs = json.loads((folder / (cat + ".json")).read_bytes())
        meta = json.loads((folder / (cat + ".json.meta.json")).read_bytes())
        for j, entry in enumerate(sorted(docs, key=lambda d: rank(d["basic"]["video"]))[:8]):
            for kind in ("basic", "hallucination"):
                r = entry[kind]
                filename = Path(r["video"]).name
                source = "external_factual" if cat == "external_nonfactual" else cat
                dest = folder / (source + "_" + filename)
                jobs[dest] = (
                    f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['revision']}/{source}/videos/{filename}"
                )
                panel.append(
                    dict(
                        id=f"{cat}_{j}_{kind}",
                        video=dest.stem,
                        path=dest.relative_to(BASE).as_posix(),
                        prompt=r["question"] + "\nAnswer only yes or no.",
                        category=cat,
                        gold=r["answer"].lower(),
                    )
                )

    def download(pair):
        dest, url = pair
        if not dest.exists():
            partial = dest.with_suffix(".partial")
            subprocess.run(
                ["curl.exe", "-fsSL", "--retry", "2", "-o", str(partial), url], check=True
            )
            subprocess.run(["ffprobe.exe", "-v", "error", str(partial)], check=True)
            partial.replace(dest)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(download, jobs.items()))
    output("videohallucer", panel)


if __name__ == "__main__":
    sys.path.insert(0, str(SUITE))
    os.environ["HF_HUB_OFFLINE"] = "1"
    parser = argparse.ArgumentParser()
    jobs = {"text": text_panels, "video": short_videos, "videohallucer": hallucinations}
    parser.add_argument("task", choices=jobs)
    jobs[parser.parse_args().task]()
