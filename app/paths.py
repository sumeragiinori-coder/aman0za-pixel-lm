"""Folder layout of the AMAN0ZA data folder (one place to change paths).

aman0za/
  app/        program code (this folder)
  datasets/   one folder per prepared dataset   (+ _hf_cache for downloads)
  models/     one folder per trained model
  userdata/   N0A Studio chats and settings
  logs/       pipeline / server logs
"""
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
DATASETS = ROOT / "datasets"
HF_CACHE = DATASETS / "_hf_cache"
MODELS = ROOT / "models"
USERDATA = ROOT / "userdata"
LOGS = ROOT / "logs"

for _d in (DATASETS, MODELS, USERDATA, LOGS):
    _d.mkdir(parents=True, exist_ok=True)
