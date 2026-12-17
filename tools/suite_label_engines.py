"""Bindings for the frozen suite-contact-01 development teacher and paired referee."""

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import suite_contact as study


def terminal(board):
    """Exact cubeless mover win with signed points and unsigned bars."""
    if max(board[1:]) > 0:
        return None
    remaining = board[0] - sum(board[1:25])
    if remaining < 15:
        return 1
    return 3 if board[0] or min(board[1:7]) < 0 else 2


def label(row, choice, grades, check_probs):
    game, turn, scores = grades
    boards = row["candidates"]
    if (game, turn) != (row["game"], row["turn"]) or choice["slot"] != row["slot"]:
        raise ValueError("Decision or routing mismatch")
    if boards != sorted(boards):
        raise ValueError("Parent tie order mismatch")
    (parent,) = choice["picks"]
    equity, teacher, corrections = [], [], {}
    exact = 0
    for i, (board, grade) in enumerate(zip(boards, scores, strict=True)):
        points = terminal(board)
        if points is not None:
            if grade is not None:
                raise ValueError("Spurious grade on terminal play")
            exact += 1
            equity.append(points)
            teacher.append([0, 0, 0, int(points >= 2), int(points == 3)])
            continue
        if grade is None or len(grade) != 6 or not all(map(math.isfinite, grade)):
            raise ValueError("Missing or non-finite GNUbg evaluation")
        mover = -grade[5]
        clean = check_probs(grade[:5], mover)
        if clean != grade[:5]:
            corrections[i] = grade[:5]
        equity.append(mover)
        teacher.append(clean)
    result = dict(row, eq=equity, teacher=teacher, parent=parent, exact=bool(exact))
    best = study.training_indices(result)[0]
    if exact and (exact != len(boards) or best != parent):
        raise ValueError("Mixed or incorrect terminal grades")
    if corrections:
        result["original_probabilities"] = corrections
    return result


def commands(paths):
    tools = paths["tools"]
    dojo = paths["dojo_data"]
    return {
        "legal": [tools / "stage12_lab", "legal"],
        "parent": [
            tools / "stage12_lab",
            "prob5",
            dojo / "puretd" / study.PLAN["parent"]["export"],
        ],
        "teacher": [
            paths["gnubg"],
            "-tqr",
            "-P",
            paths["gnubg_data"],
            "-p",
            Path(__file__).with_name("suite_teacher.py").resolve(),
        ],
        "review": [tools / "suite_contact_review", dojo / "neongammon-5.0.0/assets"],
    }


class Engines:
    def __init__(self, paths, deadline):
        self.commands = commands(paths)
        self.deadline = deadline
        self.env = dict(
            os.environ,
            SUITE_LABEL_TOOLS=str(paths["tools"]),
            PYTHONDONTWRITEBYTECODE="1",
            RAYON_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
        )
        sys.path.insert(0, str(paths["tools"]))
        try:
            from stage124_expert import check_probs

            self.check_probs = check_probs
        finally:
            sys.path.pop(0)

    def remaining(self):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Shared label budget exhausted")
        return left

    def execute(self, name, data=b"", cwd=None):
        proc = subprocess.run(
            self.commands[name],
            check=False,
            input=data,
            cwd=cwd,
            env=self.env,
            capture_output=True,
            timeout=self.remaining(),
        )
        if proc.returncode:
            raise RuntimeError(
                f"{name} exited {proc.returncode}: {proc.stderr[-1200:]!r}"
            )
        return proc

    def grade(self, lines):
        data = b"".join(lines)
        picks = self.execute("parent", data).stdout.splitlines()
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "rows.jsonl").write_bytes(data)
            proc = self.execute("teacher", cwd=folder)
            output = folder / "graded.jsonl"
            if not output.is_file():
                raise RuntimeError(f"Missing GNUbg receipt: {proc.stderr[-1200:]!r}")
            grades = output.read_bytes().splitlines()
        return [
            label(
                json.loads(row), json.loads(pick), json.loads(scores), self.check_probs
            )
            for row, pick, scores in zip(lines, picks, grades, strict=True)
        ]

    def review(self, requests):
        data = b"".join((json.dumps(req) + "\n").encode() for req in requests)
        return [
            json.loads(line)
            for line in self.execute("review", data).stdout.splitlines()
        ]

    def smoke(self):
        """One synthetic opening, then swap sides on the same review seeds."""
        board = [
            0,
            -2,
            0,
            0,
            0,
            0,
            5,
            0,
            3,
            0,
            0,
            0,
            -5,
            5,
            0,
            0,
            0,
            -3,
            0,
            -5,
            0,
            0,
            0,
            0,
            2,
            0,
        ]
        row = {"game": -1, "turn": 0, "board": board, "dice": [3, 1]}
        row.update(
            json.loads(self.execute("legal", (json.dumps(row) + "\n").encode()).stdout)
        )
        (graded,) = self.grade([(json.dumps(row) + "\n").encode()])
        pick = study.training_indices(graded)[0]
        best = row["candidates"][pick]
        if best[5] != 2 or not (0.15920 < graded["eq"][pick] < 0.15925):
            raise ValueError("Opening 31 teacher mismatch")
        other = row["candidates"][0 if pick else 1]
        seeds = list(range(2030000000, 2030000018))
        direct, swapped = self.review(
            [
                {"expert": a, "parent": b, "seeds": seeds}
                for a, b in [(best, other), (other, best)]
            ]
        )
        if (
            len(direct) != len(seeds)
            or [s for s, _, _ in direct] != seeds
            or direct != [[s, b, a] for s, a, b in swapped]
        ):
            raise ValueError("Paired seeds or rollout perspective mismatch")
        return {
            "opening_plays": len(graded["eq"]),
            "mover_equity": graded["eq"][pick],
            "parent": graded["parent"],
            "teacher": pick,
            "swapped_blocks": len(direct),
        }
