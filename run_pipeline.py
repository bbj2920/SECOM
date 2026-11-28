"""Run the pipeline from the command line.

    python run_pipeline.py                     # ingest + train every model
    python run_pipeline.py --models xgboost pls_da --cv time stratified
    python run_pipeline.py --skip-ingest --top-n 40 --max-corr 0.95   # EDA-based signal selection
"""
import argparse
import hashlib

import pandas as pd

import config
from pipeline import analysis, db, ingest, train
from pipeline.clean import validate_settings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(config.MODELS))
    ap.add_argument("--cv", nargs="*", default=[], choices=["time", "stratified"])
    ap.add_argument("--skip-ingest", action="store_true")
    ap.add_argument("--top-n", type=int, help="keep only the top N ranked signals (in-pipeline)")
    ap.add_argument("--max-corr", type=float,
                    help="skip signals with |r| above this to a better-ranked one")
    args = ap.parse_args()

    conn = db.connect(config.DB_PATH)
    if not args.skip_ingest:
        res = ingest.run(conn, config.SOURCES)
        print(f"Ingested {res['n_wafers']} wafers × {res['n_features']} signals "
              f"({res['n_fail']} fails), data hash {res['data_hash'][:12]}")

    df = ingest.load(conn)
    data_hash = db.latest_ingest(conn)["data_hash"]
    s = analysis.summary(df)
    print(f"Train {s['split']['train']} | Test {s['split']['test']}")
    sel = db.get_selection(conn, data_hash)
    run = db.latest_cleaning_run(conn, data_hash)
    if run is None:
        # The CLI has no Data cleaning page: run cleaning with the config defaults and register it.
        feats = [f for f in ingest.feature_columns(df) if sel is None or f in set(sel)]
        settings = validate_settings(None)
        summary = analysis.run_cleaning(df, feats, settings)
        key = hashlib.sha1(",".join(feats).encode()).hexdigest()[:12]
        db.add_cleaning_run(conn, data_hash, settings, key, summary)
        run = db.latest_cleaning_run(conn, data_hash)
        print("Cleaning: no run for this data yet, ran it with the config defaults")
    c = run["summary"]
    print(f"Cleaning run #{run['cleaning_id']}: {c['n_in']} → {c['n_out']} signals, dropped {c['dropped']}")

    rows = []
    for key in args.models:
        r = train.run_experiment(conn, df, key, data_hash, tuple(args.cv), features=sel,
                                 cleaning=run["settings"], cleaning_run=run["cleaning_id"],
                                 selection={"top_n": args.top_n, "max_corr": args.max_corr})
        m = r["metrics"]
        row = {"model": r["label"], "BER %": m["ber"] * 100, "recall_fail": m["recall_fail"],
               "specificity": m["specificity"], "ROC-AUC": m["roc_auc"], "PR-AUC": m["pr_auc"],
               "fit s": r["fit_seconds"]}
        for scheme, cv in (r["cv_metrics"] or {}).items():
            row[f"CV-{scheme} BER %"] = f"{cv['mean']['ber'] * 100:.1f} ± {cv['std']['ber'] * 100:.1f}"
        rows.append(row)
        print(f"  {r['label']:<26} BER {m['ber'] * 100:5.1f}%  ROC-AUC {m['roc_auc']:.3f}  ({r['run_id']})")
    print()
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
