"""Collect final_metrics.json of many SelEx(+ProtoTail) runs into one table (mean ± std over seeds).

    python tools/collect_results.py <dir with kaggle outputs> [--csv out.csv]

Run names follow kaggle_push.py: selex_<dataset>_<config>[_dg][_dp][_v1]_<imbN|ssb>_s<seed>.
Columns: D_U = SS-K-means on CLS ("Train ACC Unlabelled_v2", SelEx protocol), test = K-means on CLS.
Only LAST-epoch numbers are read (never the ORACLE lines).
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict

import numpy as np

NAME_RE = re.compile(r"^selex_(?P<ds>[a-z0-9]+)_(?P<cfg>.+)_(?P<split>imb\d+|ssb)_s(?P<seed>\d+)(?:_.*)?$")
HEADS = {"du": "ss_km_cls", "test": "km_cls"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--concat", action="store_true", help="read the [CLS||part] diagnostic heads instead")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    heads = {"du": "ss_km_concat", "test": "km_concat"} if a.concat else HEADS
    groups = defaultdict(list)
    for dirpath, _, files in os.walk(a.root):
        if "final_metrics.json" not in files:
            continue
        run = os.path.basename(dirpath)
        m = NAME_RE.match(run)
        key = (m["ds"], m["split"], m["cfg"]) if m else ("?", "?", run)
        fm = json.load(open(os.path.join(dirpath, "final_metrics.json"), encoding="utf-8"))
        row = {"seed": int(m["seed"]) if m else -1}
        for sp, h in heads.items():
            blk = fm["splits"].get(sp, {}).get(h)
            if blk:
                row.update({f"{sp}_{k}": 100 * blk[k] for k in ("all", "old", "new")})
        groups[key].append(row)
    cols = ["du_all", "du_old", "du_new", "test_all", "test_old", "test_new"]
    out = []
    print(f"heads = {heads}   (mean ± std over seeds)")
    print(f"{'dataset':8s} {'split':6s} {'config':26s} n  " + "  ".join(f"{c:>13s}" for c in cols))
    for (ds, sp, cfg), rows in sorted(groups.items()):
        cells, rec = [], {"dataset": ds, "split": sp, "config": cfg, "n": len(rows),
                          "seeds": ",".join(str(r["seed"]) for r in rows)}
        for c in cols:
            v = np.array([r[c] for r in rows if c in r], dtype=float)
            if len(v):
                sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
                cells.append(f"{v.mean():6.2f}±{sd:4.2f}")
                rec[c], rec[c + "_std"] = round(float(v.mean()), 2), round(sd, 2)
            else:
                cells.append(f"{'-':>13s}")
        print(f"{ds:8s} {sp:6s} {cfg:26s} {len(rows)}  " + "  ".join(f"{x:>13s}" for x in cells))
        out.append(rec)
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in out for k in r}))
            w.writeheader()
            w.writerows(out)
        print("written", a.csv)


if __name__ == "__main__":
    main()
