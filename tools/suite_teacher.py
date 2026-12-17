"""One private shard, executed by GNUbg's embedded Python."""

import json
import os
import sys
from pathlib import Path


def generate():
    import gnubg

    sys.path.insert(0, os.environ["SUITE_LABEL_TOOLS"])
    from gnubg_stage12 import CONTEXT, flip, native, setup

    setup(gnubg)
    cube = gnubg.cubeinfo(1, -1, 0, 0, (0, 0), 0, 0)
    context = gnubg.evalcontext(0, 2, 1, 1, 0.0)
    if context != CONTEXT or cube["jacoby"] or cube["beavers"]:
        raise ValueError("Unexpected GNUbg evaluation context")

    with open("rows.jsonl", "rb") as rows, open("pending.jsonl", "x") as grades:
        for line in rows:
            row = json.loads(line)
            scores = [
                gnubg.evaluate(native(flip(board)), cube, context)
                if max(board[1:]) > 0
                else None
                for board in row["candidates"]
            ]
            print(
                json.dumps([row["game"], row["turn"], scores], allow_nan=False),
                file=grades,
            )

    # Embedded Python exceptions need not change GNUbg's exit status.
    Path("pending.jsonl").rename("graded.jsonl")


if __name__ == "__main__":
    generate()
