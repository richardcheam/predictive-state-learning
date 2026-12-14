"""Require a separate operator to restore this run's exact preflight object."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from driver import write_json


def challenge(path, run_id, expires):
    value = {"run_id": run_id, "nonce": uuid.uuid4().hex, "expires": int(expires)}
    write_json(path, value)
    return value


def release_record(challenge_record, receipt):
    return {**challenge_record, "preflight_sha256": receipt["sha256"],
            "preflight_generation": receipt["generation"]}


def wait_for_release(read, expected, deadline, *, now=time.time, sleep=time.sleep):
    remaining = deadline - now()
    while remaining > 0:
        record = read(min(5, remaining))
        if record is not None:
            if now() >= deadline:
                raise TimeoutError("Independent recovery release arrived after its deadline")
            if record != expected:
                raise ValueError("Stale, malformed or mismatched preflight release")
            return
        sleep(max(0, min(5, deadline - now())))
        remaining = deadline - now()
    raise TimeoutError("Independent preflight recovery release timed out")


def read_gcs_release(uri, token, timeout):
    bucket, key = uri.removeprefix("gs://").split("/", 1)
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{urllib.parse.quote(key, safe='')}"
    headers = {"Authorization": f"Bearer {token}"}
    end = time.monotonic() + timeout

    def request(url):
        remaining = end - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Release read exceeded deadline")
        return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=remaining)

    try:
        with request(url) as response:
            generation = json.load(response)["generation"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    if not generation.isdecimal():
        raise ValueError("Invalid release generation")
    with request(f"{url}?alt=media&generation={generation}") as response:
        return json.loads(response.read(4096))


def release_uri(target):
    bucket, marker, run_id = target.removeprefix("gs://").split("/")
    if not target.startswith("gs://") or marker != "runs" or not run_id:
        raise ValueError("Expected a single run prefix gs://BUCKET/runs/RUN_ID")
    return f"gs://{bucket}/inputs/gates/{run_id}.json"


def publish_release(target, run_id):
    """Run on the operator workstation after verifying VM controls and Cloud Logging."""
    def cloud(*args):
        return subprocess.check_output(["gcloud", "storage", *args], timeout=120)

    uri = release_uri(target)
    receipt = json.loads(cloud("cat", f"{target}/preflight.receipt.json"))
    if receipt["artifact"] != f"{target}/preflight.tar.gz" or not str(receipt["generation"]).isdecimal():
        raise ValueError("Unexpected preflight receipt")
    with tempfile.TemporaryDirectory() as temp:
        bundle = Path(temp) / "preflight.tar.gz"
        cloud("cp", f'{receipt["artifact"]}#{receipt["generation"]}', str(bundle))
        with bundle.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if bundle.stat().st_size != receipt["bytes"] or checksum != receipt["sha256"]:
            raise ValueError("Independent preflight restore did not match receipt")
        with tarfile.open(bundle) as archive:
            with archive.extractfile("./challenge.json") as stream:
                expected = json.load(stream)
            for name in ("primary_image.png", "wrist_image.png", "sample_forecast.png"):
                with archive.extractfile(f"./{name}") as stream:
                    if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                        raise ValueError(f"Bad preflight PNG: {name}")
            if run_id.startswith("psl-branch-"):
                from branching_plan import MANIFEST_SHA256, manifest

                with archive.extractfile("./branching-pins.json") as stream:
                    proof = json.load(stream)
                if proof != dict(manifest_sha256=MANIFEST_SHA256, cases=manifest()["cases"]):
                    raise ValueError("Unexpected branching pins in independently restored bundle")
            if run_id.startswith("psl-p2a-"):
                from p2_capture import CASES

                with archive.extractfile("./p2-preflight.json") as stream:
                    proof = json.load(stream)
                with archive.extractfile("./p2-manifest.json") as stream:
                    plan = json.load(stream)["cases"]
                keys = [("libero_10", row["task"], row["trial"]) for row in plan]
                if proof["parity"] != "passed" or keys != list(CASES):
                    raise ValueError("P2 parity or case coverage failed")
                anchor = proof["receipt"]
                if anchor["artifact"] != f"{target}/p2-anchor.tar.gz" or not str(anchor["generation"]).isdecimal():
                    raise ValueError("Unexpected P2 anchor receipt")
                restored = Path(temp) / "p2-anchor.tar.gz"
                cloud("cp", f'{anchor["artifact"]}#{anchor["generation"]}', str(restored))
                with restored.open("rb") as stream:
                    if (restored.stat().st_size != anchor["bytes"]
                            or hashlib.file_digest(stream, "sha256").hexdigest() != anchor["sha256"]):
                        raise ValueError("Independent P2 anchor restore mismatch")
                if 24 * proof["case_seconds"] + 600 > proof["deadline"] - time.time():
                    raise TimeoutError("Insufficient P2 time after independent restore")
        if expected["run_id"] != run_id or target.rsplit("/", 1)[-1] != run_id or time.time() >= expected["expires"]:
            raise ValueError("Preflight challenge is for another run or expired")
        release = Path(temp) / "release.json"
        write_json(release, release_record(expected, receipt))
        cloud("cp", "--if-generation-match=0", str(release), uri)
    print(f"Restored and released {run_id} at generation {receipt['generation']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--verified-vm-and-logging", required=True, action="store_true")
    args = parser.parse_args()
    publish_release(args.target, args.run_id)


if __name__ == "__main__":
    main()
