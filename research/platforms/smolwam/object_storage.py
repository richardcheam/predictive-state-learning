"""Exact-object GCS transfers using the attached worker identity."""

import argparse
import json
from pathlib import Path
import shutil
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


def transfer(method, uri, path):
    bucket, key = uri.removeprefix("gs://").split("/", 1)
    if not uri.startswith("gs://") or not bucket or not key:
        raise ValueError("Expected an exact Cloud Storage object")
    key, _, generation = key.partition("#")
    metadata = Request(
        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
        headers={"Metadata-Flavor": "Google"},
    )
    with urlopen(metadata, timeout=5) as response:
        token = json.load(response)["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    if method == "put":
        if generation:
            raise ValueError("Create requires an unqualified object name")
        query = urlencode({"uploadType": "media", "name": key, "ifGenerationMatch": 0})
        url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?{query}"
        headers.update({"Content-Type": "application/octet-stream", "Content-Length": str(path.stat().st_size)})
        with path.open("rb") as stream, urlopen(Request(url, stream, headers), timeout=15) as response:
            result = json.load(response)
        if result["name"] != key or int(result["size"]) != path.stat().st_size:
            raise ValueError("Unexpected upload receipt")
        return result["generation"]
    if not generation.isdecimal():
        raise ValueError("Download requires an exact generation")
    params = urlencode({"alt": "media", "generation": generation})
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{quote(key, safe='')}?{params}"
    with urlopen(Request(url, headers=headers), timeout=15) as response, path.open("xb") as stream:
        shutil.copyfileobj(response, stream, length=1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("put", "get"))
    parser.add_argument("uri")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        generation = transfer(args.method, args.uri, args.path)
    except HTTPError as error:
        parser.exit(1, f"Exact-object Storage request failed (HTTP {error.code})\n")
    if generation:
        print(generation)


if __name__ == "__main__":
    main()
