"""Where the code and the simulation outputs live. Override with environment variables."""
import os
RUNS = os.environ.get("SGPE_RUNS", "/home/atomarray1/sgpe_runs")            # simulation outputs
REPO = os.environ.get("ACCORDION_REPO", "/home/atomarray1/code/accordionQO")  # this repository
AGING = REPO + "/torchgpe_v2/aging"                                          # script7.py, live_vortex.py
PY = os.environ.get("SGPE_PY", "/home/atomarray1/miniconda3/envs/torchfix/bin/python")
HERE = os.path.dirname(os.path.abspath(__file__))
