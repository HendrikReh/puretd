"""Freeze the shared, unlabelled P1 contact games. No engine or trainer required."""

import argparse
import hashlib
import json
import random
import struct
import tempfile
from collections import Counter
from pathlib import Path

SEED = 13_100_000_000
# Earlier raw games protect all positions, even those discarded from the bank.
PARTS = (("test", 3072, 25000), ("valid", 640, 5000), ("train", 4096, 50000))
TARGETS = (8, 13, 1)
START = (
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
)
KEY = struct.Struct("26b")
FILES = {"test": "sealed/test.jsonl", "valid": "valid.jsonl", "train": "train.jsonl"}
PROTOCOL = "suite-contact-splits-01"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_locked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Digest mismatch: {path.name}")
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj, sort_keys=True, indent=2), file=f)


def flip(b):
    return (b[25], *(-n for n in b[24:0:-1]), b[0])


def key(board):
    return KEY.pack(*min(tuple(board), flip(board)))


def validate_game(game, index):
    if (
        set(game) != {"game", "seed", "rows"}
        or game["game"] != index
        or game["seed"] != SEED + index
        or not game["rows"]
    ):
        raise ValueError("Unexpected game or seed")
    rng = random.Random(game["seed"])
    prior = {START}
    for turn, row in enumerate(game["rows"]):
        a, b = int(6 * rng.random()) + 1, int(6 * rng.random()) + 1
        while turn == 0 and a == b:
            b = int(6 * rng.random()) + 1
        if (
            set(row) != {"turn", "board", "dice", "slot", "candidates"}
            or row["turn"] != turn
            or row["slot"] not in range(24)
            or row["dice"] != sorted([a, b], reverse=True)
            or flip(row["board"]) not in prior
            or not any(n > 0 for n in row["board"][1:])
            or not (row["board"][0] or min(row["board"][1:25]) < 0)
        ):
            raise ValueError(f"Broken game at {index}/{turn}")
        prior = set(map(tuple, row["candidates"]))
        if not prior or len(prior) != len(row["candidates"]):
            raise ValueError("Empty or duplicate legal alternatives")
        for board in prior:
            if (
                len(board) != 26
                or min(board[0], board[25]) < 0
                or sum(n for n in board[1:] if n > 0) > 15
                or not 1 <= board[0] - sum(n for n in board[1:] if n < 0) <= 15
            ):
                raise ValueError("Invalid checker counts")
    if not any(max(b[1:]) == 0 for b in prior):
        raise ValueError("Truncated game")


def games(path):
    with path.open("rb") as stream:
        index = 0
        for part, count, _ in PARTS:
            for _ in range(count):
                line = stream.readline()
                game = json.loads(line)
                validate_game(game, index)
                yield part, game, hashlib.sha256(line).hexdigest()
                index += 1
        if stream.read(1):
            raise ValueError("Unexpected extra games")


def queries(raw, dest):
    source = sha(raw)
    ids = set()
    turns = 0
    for _, game, _ in games(raw):
        for row in game["rows"]:
            ids.add(key(row["board"]))
            ids.update(map(key, row["candidates"]))
            turns += 1
    if sha(raw) != source:
        raise ValueError("Game file changed")
    with (dest / "queries.bin").open("xb") as f:
        f.writelines(sorted(ids))
    info = {
        "protocol": PROTOCOL,
        "raw": source,
        "keys": sha(dest / "queries.bin"),
        "unique": len(ids),
        "turns": turns,
    }
    save(dest / "queries.json", info)
    print(json.dumps(info))


def keep(row, blocked, earlier, roots, scope):
    root = key(row["board"])
    positions = {root, *map(key, row["candidates"])}
    scope.update(positions)
    if not 1 <= row["slot"] <= 16:
        return "other"
    if len(row["candidates"]) == 1:
        return "forced"
    if not blocked.isdisjoint(positions):
        return "historical"
    if not earlier.isdisjoint(positions):
        return "earlier_split"
    if root in roots:
        return "duplicate"
    roots.add(root)
    return "kept"


def exclusions(source, raw, expected):
    info = read_locked(source / "history.json", expected)
    query = read_locked(source / "queries.json", info["queries"])
    data = source / "blocked.bin"
    if (
        query["protocol"] != PROTOCOL
        or query["raw"] != sha(raw)
        or query["keys"] != sha(source / "queries.bin")
        or info["blocked"] != sha(data)
        or info["streams"] != 81296
        or info["screen_games"] != 500000
        or info["inherited"] != 14473134
        or info["live_turns"] != 21162
        or info["snake"] != 7200
        or not info["private"]
        or not info["additional"]
        or set(info["hits"]) != {"inherited", "screen", "cube"}
    ):
        raise ValueError("Incomplete history or mismatched queries")
    with data.open("rb") as f:
        blocked = set(iter(lambda: f.read(KEY.size), b""))
    if (
        not blocked
        or len(blocked) != info["unique"]
        or len(blocked) * KEY.size != data.stat().st_size
    ):
        raise ValueError("Invalid exclusion records")
    return blocked, query


def freeze(source, dest, expected):
    if dest.exists():
        raise FileExistsError(dest)
    raw = source / "proposed.jsonl"
    blocked, query = exclusions(source, raw, expected)
    index, records, protected = 0, {}, set()
    stream = games(raw)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        bank = Path(temp) / "bank"
        (bank / "sealed").mkdir(parents=True, mode=0o700)
        for part, count, minimum in PARTS:
            stats, slots = Counter(), Counter()
            roots, scope = set(), set()
            game_hashes = []
            path = bank / FILES[part]
            with path.open("x") as out:
                for _ in range(count):
                    name, game, digest = next(stream)
                    if name != part:
                        raise ValueError("Partition mismatch")
                    game_hashes.append(digest)
                    for row in game["rows"]:
                        status = keep(row, blocked, protected, roots, scope)
                        stats[status] += 1
                        if status == "kept":
                            slots[row["slot"]] += 1
                            record = {
                                "game": game["game"],
                                "seed": game["seed"],
                                "player": row["turn"] % 2,
                                **row,
                            }
                            print(json.dumps(record, separators=(",", ":")), file=out)
            if stats["kept"] < minimum or (
                part != "test" and any(not slots[t] for t in TARGETS)
            ):
                raise ValueError(f"Insufficient {part} coverage: {stats['kept']}")
            protected.update(scope)
            records[part] = {
                "first_game": index,
                "games": count,
                "turns": stats.total(),
                "counts": dict(stats),
                "identities": len(scope),
                "sha256": sha(path),
                "game_sha256": game_hashes,
            }
            if part != "test":
                records[part]["slots"] = dict(slots)
            index += count
            print(part, dict(stats), flush=True)
        if (
            next(stream, None) is not None
            or len(protected) != query["unique"]
            or sum(s["turns"] for s in records.values()) != query["turns"]
            or sha(raw) != query["raw"]
        ):
            raise ValueError("Query coverage mismatch")
        manifest = {
            "protocol": PROTOCOL,
            "seed": SEED,
            "parts": records,
            "history": expected,
            "query": query,
            "writer": sha(Path(__file__)),
            "context": {
                "engine": "Stage 11R",
                "ply": 1,
                "cubeful": False,
                "bearoff": False,
                "match": False,
                "player": "opening roller is 0",
                "labels": False,
                "perspective": "mover",
            },
        }
        save(bank / "manifest.json", manifest)
        bank.rename(dest)
    print(sha(dest / "manifest.json"))


def verify(dest, expected):
    bank = dest
    manifest = read_locked(bank / "manifest.json", expected)
    if manifest["protocol"] != PROTOCOL or manifest["seed"] != SEED:
        raise ValueError("Unknown split protocol")
    for part, _, _ in PARTS:
        if sha(bank / FILES[part]) != manifest["parts"][part]["sha256"]:
            raise ValueError(f"Changed {part} bank")
    print("All three data files match the pinned manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("queries", "freeze", "verify"):
        command = commands.add_parser(name)
        if name == "queries":
            command.add_argument("raw", type=Path)
        elif name == "freeze":
            command.add_argument("source", type=Path)
        command.add_argument("dest", type=Path)
        if name != "queries":
            command.add_argument(
                "expected",
                help="Pinned SHA-256 of history (freeze) or manifest (verify)",
            )
    args = vars(parser.parse_args())
    {"queries": queries, "freeze": freeze, "verify": verify}[args.pop("action")](**args)


if __name__ == "__main__":
    main()
