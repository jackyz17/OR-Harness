"""python -m wm_replay --help"""
import argparse
import json
from pathlib import Path

from .assets import Source
from .common import outside_source, read_json, rows, write_json, write_rows
from .dataset import extract, validate
from .evaluator import evaluate, compare
from .runner import prepare, run


def result_files(path):
    path = Path(path)
    selected = None
    for parent in [path, *path.parents]:
        manifest = parent / "manifest.json"
        if manifest.exists():
            selected = {g["run_key"] for g in read_json(manifest)["actual_groups"]}
            break
    return [value for p in sorted(path.rglob("result.json")) if
            (value := read_json(p)) and (selected is None or value["run_key"] in selected)]


def main(argv=None):
    p=argparse.ArgumentParser(description="Independent WM Replay over read-only OR-Harness assets.")
    sub=p.add_subparsers(dest="command",required=True)
    inv=sub.add_parser("inventory")
    inv.add_argument("--home",required=True)
    inv.add_argument("--output")
    data=sub.add_parser("build-dataset")
    data.add_argument("--home",required=True)
    data.add_argument("--output",required=True)
    for flag in ("task","family","solver"):
        data.add_argument("--"+flag,action="append",default=[])
    for flag in ("since","until"):
        data.add_argument("--"+flag,type=float)
    data.add_argument("--limit",type=int)
    data.add_argument("--seed",type=int,default=0)
    data.add_argument("--split",choices=["development","evaluation"])
    data.add_argument("--include-replans",action="store_true")
    val=sub.add_parser("validate")
    val.add_argument("--dataset",required=True)
    for name in ("dry-run","run"):
        cmd=sub.add_parser(name)
        cmd.add_argument("--config",required=True)
    ev=sub.add_parser("evaluate")
    ev.add_argument("--results",required=True)
    ev.add_argument("--output")
    comp=sub.add_parser("compare")
    comp.add_argument("--left",required=True)
    comp.add_argument("--right",required=True)
    comp.add_argument("--output")
    args=p.parse_args(argv)
    if getattr(args,"output",None) and getattr(args,"home",None):
        outside_source(args.output,args.home)
    if args.command=="inventory":
        with Source(args.home) as source:
            value=source.inventory()
    elif args.command=="build-dataset":
        with Source(args.home) as source:
            samples=extract(source,tasks=args.task,families=args.family,solvers=args.solver,
                            since=args.since,until=args.until,seed=args.seed,
                            first_only=not args.include_replans)
            if args.split:
                samples=[s for s in samples if s["split"]==args.split]
            if args.limit is not None:
                if args.limit<0:
                    raise ValueError("limit must be non-negative")
                samples=samples[:args.limit]
            write_rows(args.output,samples)
            value={"samples":len(samples),"eligible":sum(not validate(s) for s in samples),
                   "asset_id":source.identity}
        print(json.dumps(value,ensure_ascii=False))
        return 0
    elif args.command=="validate":
        checks={s["sample_id"]:validate(s) for s in rows(args.dataset)}
        value={"samples":len(checks),"eligible":sum(not e for e in checks.values()),"errors":checks}
    elif args.command in ("dry-run","run"):
        config=read_json(args.config)
        config_dir=Path(args.config).resolve().parent
        for field in ("home","dataset","captures","output"):
            if config.get(field):
                config[field]=str((config_dir/config[field]).resolve())
        if args.command=="run":
            value=run(config,base_dir=config_dir)
        else:
            _,value=prepare(config,base_dir=config_dir)
    elif args.command=="evaluate":
        value=evaluate(result_files(args.results))
    else:
        value=compare(result_files(args.left),result_files(args.right))
    if getattr(args,"output",None):
        write_json(args.output,value)
    print(json.dumps(value,ensure_ascii=False,indent=2))
    return 0
