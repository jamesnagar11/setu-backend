"""Prepare the files used by Setu's embedding, Hinglish and VAD models."""

import argparse
import hashlib
import json
import os
import time
from http.client import IncompleteRead
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
E5 = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/"
SWIFT = "https://huggingface.co/parismitaglobalsolutions/indicconformer-sherpa-onnx/resolve/9721eb71eea141fae0982cfcdb9dd2e3d4953c4a/"
VAD = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)


def source(name):
    if name.startswith("mmarco/"):
        return (
            "https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/resolve/1427fd652930e4ba29e8149678df786c240d8825/"
            + name.split("/", 1)[1]
        )
    if name == "qwen3/tokenizer.json":
        return "https://huggingface.co/Qwen/Qwen3-1.7B/resolve/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/tokenizer.json"
    if name.startswith("multilingual-e5-small/"):
        return E5 + name.split("/", 1)[1]
    if name.startswith("hi-hinglish-swift/"):
        return SWIFT + name
    if name == "silero_vad.onnx":
        return VAD
    raise ValueError(f"Unknown model file: {name}")


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def prepare(target, url, expected, *, check=False):
    if valid(target, expected):
        return False
    if check:
        raise ValueError(f"Missing or invalid model file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        with NamedTemporaryFile(dir=target.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            with urlopen(url, timeout=90) as response, temp.open("wb") as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
            if not valid(temp, expected):
                raise ValueError(f"Checksum mismatch for {target.name}")
            os.replace(temp, target)
            return True
        except (OSError, IncompleteRead, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify offline without downloading"
    )
    parser.add_argument(
        "--embeddings-only", action="store_true", help="Skip voice models"
    )
    parser.add_argument("--workflow-only", action="store_true")
    args = parser.parse_args()
    files = json.loads(Path(__file__).with_name("model_hashes.json").read_text())
    downloaded = total = 0
    for name, expected in files.items():
        if args.workflow_only and not name.startswith(("mmarco/", "qwen3/")):
            continue
        if args.embeddings_only and not name.startswith("multilingual-e5-small/"):
            continue
        print(f"Checking {name}", flush=True)
        downloaded += prepare(
            ROOT / "models" / name, source(name), expected, check=args.check
        )
        total += 1
    print(f"Verified {total} model files. Downloaded {downloaded}.")


if __name__ == "__main__":
    main()
