#!/usr/bin/env python
"""Download base models from ModelScope.

Hugging Face is not reachable from some networks, so the base models are
fetched from the ModelScope mirror instead. Pass one or more model names
(without the ``unsloth/`` prefix) as arguments.

Usage:
    python scripts/download.py Qwen3.5-0.8B Qwen3.5-2B Qwen3.5-4B

Environment:
    MODELSCOPE_CACHE  Where models are cached (default: ~/.cache/modelscope)
"""
import os
import sys

os.environ.setdefault("MODELSCOPE_CACHE", os.path.expanduser("~/.cache/modelscope"))

from modelscope import snapshot_download  # noqa: E402

REPO_PREFIX = "unsloth/"


def main(names):
    if not names:
        print("usage: download.py <model> [<model> ...]", file=sys.stderr)
        return 2
    for name in names:
        print(f">>> {name}", flush=True)
        path = snapshot_download(REPO_PREFIX + name)
        print(f"<<< done: {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
