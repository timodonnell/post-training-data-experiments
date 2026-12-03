"""Reuse the preceding experiment's transport, verifier and rollout harness."""

import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent / "2026-12-02-taskforge-artifact-completion"
sys.path.insert(0, str(BASELINE))

OpenRouterClient = import_module("client").OpenRouterClient
baseline_rollout = import_module("evaluate").one
Case = import_module("support").Case
check_instance = import_module("validation").check_instance
