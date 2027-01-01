"""Folders, relative to this file. Override with environment variables:
PERSIST_RUNS (folder with one subfolder per condition), PERSIST_RESULTS (where output is written)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))           # .../persist
REPO = os.path.dirname(ROOT)
RUNS = os.environ.get("PERSIST_RUNS", f"{ROOT}/runs/main")
LONG, PILOT, REFERENCE = f"{ROOT}/runs/long", f"{ROOT}/runs/pilot", f"{ROOT}/runs/reference"
RESULTS = os.environ.get("PERSIST_RESULTS", f"{ROOT}/results"); os.makedirs(RESULTS, exist_ok=True)
sys.path.insert(0, REPO)                                                    # for torchgpe_v2.aging.persist_
