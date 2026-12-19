"""Test archived modules using synthetic inputs, with no model, GPU or cohort files."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
GROUPS = {
    "methods": (["methods/coalition", "methods/label_savings", "tests"],
                ["test_methods"]),
    "charls": (["runtime/T1_FULL"],
               ["test_path_core", "test_evaluate", "test_bridge",
                "test_old_source", "test_old_curves"]),
    "five": (["runtime/GROUP_128", "runtime/POINTWISE_128", "runtime/FAST_128",
              "runtime/FULL_5070", "runtime/algo", "runtime"],
             ["test_engine.EngineTests", "test_pointwise.RouteTests", "test_grouping.Groups",
              "test_screen.InputDecision", "test_study12.Study"]),
}


def run(name):
    folders, cases = GROUPS[name]
    sys.path[:0] = [str(ROOT / folder) for folder in folders]
    suite = unittest.defaultTestLoader.loadTestsFromNames(cases)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if outcome.wasSuccessful() and outcome.testsRun and not outcome.skipped else 1


if __name__ == "__main__":
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", TABPFN_DISABLE_TELEMETRY="1",
                      MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="1")
    if len(sys.argv) == 2 and sys.argv[1] in GROUPS:
        sys.exit(run(sys.argv[1]))
    if len(sys.argv) != 1:
        sys.exit("Usage: python -B verify.py [methods|charls|five]")
    for group in GROUPS:
        if group == "five" and sys.platform != "win32":
            print("The Windows checkpoint and recovery tests require Windows.", flush=True)
            continue
        print(f"Running {group}", flush=True)
        subprocess.run([sys.executable, "-I", "-B", str(ROOT / "verify.py"), group],
                       cwd=ROOT, check=True)
