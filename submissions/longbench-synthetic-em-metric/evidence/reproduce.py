#!/usr/bin/env python3
"""CPU-only LongBench synthetic-task metric check. No model calls or network.
Reads original metrics.py and eval.py at pinned Git revisions using git show,
executes the original eval.py on self-authored JSONL fixtures. Unused imports
are stubbed to raise if invoked. Optional public archive check logs counts only.
"""
import argparse
import collections
import decimal
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
import types
import zipfile

REVISIONS = [
    ("preprint-date", "5998677d87ee7d0c1c6f3b694ee5813ae392cf25", ""),
    ("ACL-week", "26505c81c149b0b6232e9e1ae4e9bac2477f0397", ""),
    ("current", "2e00731f8d0bff23dc4325161044d0ed8af94c1e", "LongBench/"),
]
TASKS = {
    "passage_count": ("7", "8", "7 or 8", "Answer: 7"),
    "passage_retrieval_en": ("Paragraph 7", "Paragraph 8", "Paragraph 7 or Paragraph 8", "Answer: Paragraph 7"),
    "passage_retrieval_zh": ("段落7", "段落8", "段落7或段落8", "答案：段落7"),
}
CASES = {
    "correct": (["g"], 100, 100),
    "wrong": (["w"], 0, 0),
    "empty": (["empty"], 0, 0),
    "ambiguous": (["a"], 50, 0),
    "correct_and_wrong": (["g", "w"], 50, 50),
    "correct_and_ambiguous": (["g", "a"], 75, 50),
    "wrapper": (["wrap"], 100, 0),
}
DATA_SHA = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
TABLE = {
    "GPT-3.5-Turbo-16k": ["4.5", "71.0", "77.5"],
    "Llama2-7B-chat-4k": ["2.1", "9.8", "0.5"],
    "LongChat-v1.5-7B-32k": ["1.0", "30.5", "7.6"],
    "XGen-7B-8k": ["2.1", "8.5", "3.5"],
    "InternLM-7B-8k": ["3.0", "6.0", "0.9"],
    "ChatGLM2-6B": ["2.5", "3.0", "6.5"],
    "ChatGLM2-6B-32k": ["1.5", "77.0", "64.5"],
    "Vicuna-v1.5-7B-16k": ["6.5", "4.5", "5.0"],
}

def emit(obj):
    print(json.dumps(obj, ensure_ascii=False, sort_keys=True))

def fail_unused(*args, **kwargs):
    raise AssertionError("An unused metric dependency was invoked")

def run_original(src, working, model):
    # All dependencies in the three metrics are stdlib; numpy is used by
    # eval.py; jieba, fuzzywuzzy and rouge are not used in these tasks.
    import contextlib, io
    stubs = {}
    for name, attrs in [
        ("jieba", {"cut": fail_unused}),
        ("fuzzywuzzy", {"fuzz": types.SimpleNamespace(ratio=fail_unused)}),
        ("rouge", {"Rouge": fail_unused}),
    ]:
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        stubs[name] = m
    saved = {k: sys.modules.get(k) for k in [*stubs, "metrics"]}
    cwd, argv, path = Path.cwd(), sys.argv[:], sys.path[:]
    try:
        sys.modules.update(stubs)
        sys.modules.pop("metrics", None)
        sys.path.insert(0, str(src))
        os.chdir(working)
        sys.argv = [str(src / "eval.py"), "--model", model]
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(src / "eval.py"), run_name="__main__")
        return json.loads((working / "pred" / model / "result.json").read_text())
    finally:
        for k,v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        os.chdir(cwd)
        sys.argv, sys.path = argv, path

def test(repo):
    for tag, rev, prefix in REVISIONS:
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            src = root / "source"
            src.mkdir()
            for fn in ("eval.py", "metrics.py"):
                data = subprocess.check_output(["git", "-C", str(repo), "show", f"{rev}:{prefix}{fn}"])
                (src/fn).write_bytes(data)
            for case, (keys, expected, strict_expected) in CASES.items():
                folder = root / "pred" / case
                folder.mkdir(parents=True)
                strict = {}
                for task, (gold, wrong, ambiguous, wrapper) in TASKS.items():
                    choices = {"g":gold, "w":wrong,"a":ambiguous, "wrap":wrapper, "empty":""}
                    preds = [choices[key] for key in keys]
                    strict[task] = 100 * sum(p.strip() == gold for p in preds)/len(preds)
                    rows = [{"pred":p,"answers":[gold],"all_classes":None} for p in preds]
                    (folder / (task + ".jsonl")).write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
                actual = run_original(src, root, case)
                assert actual == {task:expected for task in TASKS}, (tag,case,actual)
                assert strict == {task:strict_expected for task in TASKS}, (tag,case,strict)
                emit({"revision":tag,"case":case,"original_eval_percent":actual,"strict_em_percent":strict})

def check_table():
    # Table 1 gives 200 for each of the three tasks; Table 3 displays one decimal.
    # Decimal arithmetic: 100*k/200 exactly equals multiples of 0.5.
    # All grid values already have <=1 fractional decimal; decimal rounding cannot produce off-grid values.
    D = decimal.Decimal
    possible = {D(100)*D(k)/D(200) for k in range(201)}
    off = []
    for model, cells in TABLE.items():
        for i, value in enumerate(cells,1):
            if D(value) not in possible:
                off.append({"model":model,"table_3_column":f"5-{i}","printed_percent":value})
    assert len(off)==5, off
    emit({"table_3_grid_check":{"cells":24,"off_grid":off,"condition":"one run, all 200 examples, binary equal-weight EM"}})

def check_data(path):
    with path.open("rb") as f:
        h=hashlib.file_digest(f,"sha256").hexdigest()
    assert h==DATA_SHA, h
    with zipfile.ZipFile(path) as z:
        for task in TASKS:
            name="data/"+task+".jsonl"
            counts=collections.Counter()
            form=0
            format_regex=r"\d+" if task=="passage_count" else (r"Paragraph \d+" if task.endswith("_en") else r"段落\d+")
            for line in z.open(name):
                answers = json.loads(line)["answers"]
                counts[len(answers)]+=1
                form+=all(re.fullmatch(format_regex,str(a)) is not None for a in answers)
            assert counts == {1:200} and form==200
            emit({"dataset":task,"count":200,"single_reference":counts[1],"expected_reference_format":form})
        # Alternative initial hypothesis: list mutation under nested label names.
        # Inspect only the label vocabulary and report aggregate counts.
        for name in ("trec","lsht","trec_e"):
            vocab=collections.Counter()
            for line in z.open("data/"+name+".jsonl"):
                vocab.update([tuple(json.loads(line)["all_classes"])])
            assert len(vocab)==1
            cs=next(iter(vocab))
            sub=sum(a!=b and a in b for a in cs for b in cs)
            assert sub==0
            emit({"alternative_check":name,"rows":sum(vocab.values()),"class_count":len(cs),"proper_substring_pairs":sub})
    emit({"public_archive_sha256_verified":h})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    p.add_argument("--dataset-zip",type=Path)
    args=p.parse_args()
    import numpy
    emit({"python":sys.version.split()[0],"numpy":numpy.__version__,"revisions":[r[1] for r in REVISIONS]})
    test(args.repo.resolve())
    check_table()
    if args.dataset_zip:
        check_data(args.dataset_zip)
    else:
        emit({"dataset_check":"not run; pass public pinned archive with --dataset-zip"})
    print("PASS: all local evaluator, independent EM, and grid assertions passed.")
