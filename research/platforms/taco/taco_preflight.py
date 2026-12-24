"""Validate the compatibility report and the restored zero-command evidence."""

import re
import sys
from pathlib import Path


def checker(path):
    report = path.read_text()
    verdicts = re.findall(r"System checking result:\s*([A-Z]+)\b", report)
    if verdicts != ["PASSED"] or "Unable to access GPU(s) configuration" in report:
        raise ValueError(f"Unacceptable Isaac Sim compatibility verdict: {verdicts}")


def validate(folder):
    checker(folder / "compatibility.log")
    for task in range(2):
        evidence = folder / f"task-{task}" / "events"
        expected = {"000-request.npz", "000-response.npz", "000-boundary.npz"}
        actual = {file.name for file in evidence.iterdir()}
        if actual != expected:
            raise ValueError(f"Incomplete or unexpected zero-command evidence: {task}")
        from recorder import array
        import numpy as np

        for name in expected:
            with np.load(evidence / name, allow_pickle=False) as record:
                for key in record.files:
                    array(record[key])
                if name.endswith("response.npz") and record["actions"].shape != (
                    50,
                    13,
                ):
                    raise ValueError("Invalid policy response")
                if name.endswith("request.npz") and record["markers"].shape != (
                    9,
                    440,
                    2,
                ):
                    raise ValueError("Invalid tactile observation")


if __name__ == "__main__":
    checker(Path(sys.argv[1]))
