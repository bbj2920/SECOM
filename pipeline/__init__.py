"""SECOM data pipeline: ingest → validate → clean → stats/EDA → train → evaluate.

Nothing in this package imports Flask, so every stage can be run from the
command line (run_pipeline.py), from tests, or from the API.
"""
