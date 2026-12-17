"""Unlabelled parent trajectories and an independent checker for Contact 02."""

import ctypes
import json
import random
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched

import suite02 as protocol
import suite_replay as replay
import suite_splits as split

from backgammon_engine import BoardState, get_legal_plays, switch_turn

PARTS = ("test", "validation", "train")


def game_ids(part):
    config = protocol.PART[part]
    return range(config["first"], config["first"] + config["games"])


def rolls(seed):
    """Match the pinned Stage 11R generator, including the opening rule."""
    rng = random.Random(seed)
    for turn in range(1024):
        a, b = int(6 * rng.random()) + 1, int(6 * rng.random()) + 1
        while not turn and a == b:
            b = int(6 * rng.random()) + 1
        yield [max(a, b), min(a, b)]


def init():
    global parent, api, legal, plays, slot
    from c_api import puretd_py as api

    parent = api.Engine(str(protocol.PARENT), backend="neon")
    legal = parent.lib.get_legal_plays
    legal.argtypes = [
        ctypes.POINTER(api._CBoardState),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(api._CPlay),
        ctypes.c_int,
    ]
    legal.restype = ctypes.c_int
    plays = (api._CPlay * api.MAX_PLAYS)()
    slot = ctypes.CDLL(str(protocol.ROUTE)).suite_slot
    slot.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    slot.restype = ctypes.c_size_t


def parent_game(index, *, base):
    seed = base + index
    state = BoardState.initial()
    rows = []
    for turn, dice in enumerate(rolls(seed)):
        board = replay.view(state, state.turn)
        route = slot((ctypes.c_int32 * 26)(*board))
        n = legal(ctypes.byref(api._python_to_c(state)), *dice, plays, len(plays))
        choice, after, _ = parent.best_move(state, dice)
        if not 0 <= n < len(plays) or (choice == -1) != (n == 0) or choice >= n:
            raise ValueError("Bad parent play")
        candidates = [
            replay.view(api._c_to_python(plays[i].resulting_state), state.turn)
            for i in range(n)
        ]
        if n and replay.view(after, state.turn) != candidates[choice]:
            raise ValueError("Native successor mismatch")
        rows.append(
            {
                "turn": turn,
                "board": board,
                "dice": dice,
                "slot": route,
                "candidates": sorted(candidates) or [board],
            }
        )
        state = after if n else switch_turn(state)
        if state.is_game_over():
            return (
                json.dumps(
                    {"game": index, "seed": seed, "rows": rows}, separators=(",", ":")
                )
                + "\n"
            ).encode()
    raise ValueError("Truncated parent game")


def generate(binary, raw, deadline, experiment=protocol.CONTACT02):
    with raw.open("xb") as stream:
        subprocess.run(
            [
                binary,
                "propose",
                str(experiment.seed_base),
                str(len(game_ids("test"))),
            ],
            stdout=stream,
            check=True,
            timeout=protocol.remaining(deadline),
        )
        with ProcessPoolExecutor(
            max_workers=protocol.LIMIT["game_workers"], initializer=init
        ) as pool:
            for part in PARTS[1:]:
                for line in pool.map(
                    partial(parent_game, base=experiment.seed_base),
                    game_ids(part),
                    chunksize=8,
                    buffersize=18,
                ):
                    protocol.remaining(deadline)
                    stream.write(line)
                print("Generated", part, flush=True)


def games(raw, terminal_counts=None, *, experiment=protocol.CONTACT02):
    with raw.open("rb") as stream:
        for part in PARTS:
            for i in game_ids(part):
                game = json.loads(stream.readline())
                if (
                    set(game) != {"game", "seed", "rows"}
                    or game["game"] != i
                    or game["seed"] != experiment.seed_base + i
                    or not 1 <= len(game["rows"]) <= 1024
                ):
                    raise ValueError("Unexpected game or seed")
                prior = [list(split.START)]
                dice = rolls(game["seed"])
                for turn, row in enumerate(game["rows"]):
                    if (
                        set(row) != {"turn", "board", "dice", "slot", "candidates"}
                        or row["turn"] != turn
                        or row["dice"] != next(dice)
                        or list(split.flip(row["board"])) not in prior
                        or row["slot"] not in range(24)
                        or not row["candidates"]
                    ):
                        raise ValueError(f"Bad chain at {i}/{turn}")
                    prior = row["candidates"]
                if not any(max(b[1:]) == 0 for b in prior):
                    raise ValueError("Nonterminal game")
                # Stage 11R and its lab share the same generator. Verify the
                # finished turn before testing whether it was a real choice.
                if part == "test":
                    end = game["rows"][-1]
                    end["candidates"] = check_last_checker(
                        end["board"],
                        end["dice"],
                        prior,
                        Counter() if terminal_counts is None else terminal_counts,
                    )
                yield part, game
        if stream.read(1):
            raise ValueError("Extra games")


def check_last_checker(board, dice, candidates, counts):
    """Validate terminal shortcuts against the maximum-dice rule.

    The pinned lab can emit a one-die win even when the small die must
    hit a blot first. Only the redundant direct bearoff can be removed.
    """
    if sum(max(0, x) for x in board[1:]) != 1:
        return candidates
    counts["last_checker"] += 1
    points = list(board[1:25])
    state = BoardState(
        points,
        [board[25], board[0]],
        [14, 15 - board[0] + sum(min(x, 0) for x in points)],
    )
    legal = get_legal_plays(state, tuple(dice))
    expected = sorted(list(replay.view(s, 0)) for _, s in legal) or [list(board)]
    if expected == candidates:
        return expected
    point = next(i for i in range(1, 26) if board[i] == 1)
    low, high = sorted(dice)
    direct = list(board)
    direct[point] = 0
    if not (
        low < point <= high
        and board[point - low] == -1
        and len(legal) == 1
        and len(legal[0][0]) == 2
        and candidates == sorted([*expected, direct])
    ):
        raise ValueError("Unexplained last-checker discrepancy")
    counts["short_terminal_removed"] += 1
    return expected


def verify_terminal(board, dice, expected):
    """Verify a forced last-checker hit again with the separate C move generator."""
    points = list(board[1:25])
    state = BoardState(
        points,
        [board[25], board[0]],
        [14, 15 - board[0] + sum(min(x, 0) for x in points)],
    )
    if "legal" not in globals():
        init()
    n = legal(ctypes.byref(api._python_to_c(state)), *dice, plays, len(plays))
    if (
        n != 1
        or plays[0].num_moves != 2
        or [list(replay.view(api._c_to_python(plays[0].resulting_state), 0))]
        != expected
    ):
        raise ValueError("Final hit not independently confirmed")


def expand(lab, rows, deadline, counts=None):
    for batch in batched(rows, 2048):
        payload = b"".join(
            (json.dumps({"board": r["board"], "dice": r["dice"]}) + "\n").encode()
            for r in batch
        )
        output = subprocess.run(
            [lab, "legal"],
            input=payload,
            stdout=subprocess.PIPE,
            check=True,
            timeout=protocol.remaining(deadline),
        )
        for row, line in zip(batch, output.stdout.splitlines(), strict=True):
            result = json.loads(line)
            if counts is not None:
                before = result["candidates"]
                result["candidates"] = check_last_checker(
                    row["board"], row["dice"], result["candidates"], counts
                )
                if result["candidates"] != before:
                    verify_terminal(row["board"], row["dice"], result["candidates"])
            if "slot" in row and (
                row["slot"] != result["slot"]
                or row["candidates"] != result["candidates"]
            ):
                raise ValueError("Independent legal or routing mismatch")
            yield row["board"], result["candidates"]


def identities(lab, rows, deadline, counts=None):
    for board, candidates in expand(lab, rows, deadline, counts):
        yield split.key(board)
        yield from map(split.key, candidates)


def historical_rolls(path):
    with path.open("rb") as stream:
        while packet := stream.read(8192 * replay.ROOT_ROLL.size):
            for values in replay.ROOT_ROLL.iter_unpack(packet):
                yield {"board": values[:26], "dice": values[26:]}
