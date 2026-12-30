"""Label-free game partitions for suite training. Never read a test label here."""

from collections import Counter
import hashlib
import json

from backgammon_engine import BoardState, get_legal_plays
from tools.suite_splits import KEY, key

VERSION = "suite-games-v1"
PARTS = ("test", "validation", "train")


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def root_state(board):
    """Decode a signed suite root from the actor's perspective."""
    if (len(board) != 26 or any(type(x) is not int for x in board)
            or min(board[0], board[25]) < 0):
        raise ValueError("Invalid board")
    points = board[1:25]
    bar = [board[25], board[0]]
    off = [15 - bar[0] - sum(max(x, 0) for x in points),
           15 - bar[1] + sum(min(x, 0) for x in points)]
    if not all(0 <= n < 15 for n in off):
        raise ValueError("Invalid or terminal root")
    return BoardState(points=points, bar=bar, off=off)


def identities(board, dice):
    """IDs use the signed lexicographic minimum before packing, including bars."""
    if len(dice) != 2 or any(type(d) is not int or not 1 <= d <= 6 for d in dice):
        raise ValueError("Invalid dice")
    plays = get_legal_plays(root_state(board), tuple(dice))
    children = {key([s.bar[1], *s.points, s.bar[0]]).hex() for _, s in plays}
    root = key(board).hex()
    return root, sorted(children or {root})


def validate_row(row):
    fields = {"source", "game", "trajectory", "group", "partition", "turn",
              "board", "dice", "actor", "away", "cube", "owner", "jacoby", "crawford"}
    if set(row) != fields or row["partition"] not in PARTS:
        raise ValueError("Invalid or labelled game record")
    for field in ("source", "game", "trajectory", "group"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"Missing {field} identity")
    if (type(row["turn"]) is not int or row["turn"] < 0
            or type(row["actor"]) is not int or row["actor"] not in (0, 1)
            or row["owner"] not in ("centered", "player", "opponent")
            or type(row["cube"]) is not int or row["cube"] < 1
            or row["cube"] & (row["cube"] - 1)
            or len(row["away"]) != 2 or any(type(x) is not int or x < 0 for x in row["away"])
            or bool(row["away"][0]) != bool(row["away"][1])
            or type(row["jacoby"]) is not bool or type(row["crawford"]) is not bool
            or (row["crawford"] and 1 not in row["away"])
            or (row["jacoby"] and any(row["away"]))):
        raise ValueError("Invalid evaluation context")


def freeze(rows, namespace, protected=()):
    """Audit preassigned games before any labels, siblings or augmentations exist."""
    if not isinstance(namespace, str) or not namespace.strip():
        raise ValueError("Missing seed namespace")
    excluded = sorted(set(protected))
    for value in excluded:
        if (not isinstance(value, str) or len(value) != 52
                or len(raw := bytes.fromhex(value)) != KEY.size
                or key(KEY.unpack(raw)).hex() != value):
            raise ValueError("Invalid exclusion identity")
    assignments = {}
    seen = set()
    parts = {p: [] for p in PARTS}
    for row in rows:
        validate_row(row)
        part = row["partition"]
        for field in ("game", "trajectory", "group"):
            identity = (row["source"], field, row[field])
            if assignments.setdefault(identity, part) != part:
                raise ValueError(f"Cross-partition {field}")
        turn = (row["source"], row["game"], row["trajectory"], row["turn"], tuple(sorted(row["dice"])))
        if turn in seen:
            raise ValueError("Duplicate turn")
        seen.add(turn)
        parts[part].append(row)

    earlier = set()
    blocked = set(excluded)
    result = {}
    for part in PARTS:
        scope = set()
        counts = Counter()
        records = []
        for row in sorted(parts[part], key=digest):
            root, successors = identities(row["board"], row["dice"])
            keys = {root, *successors}
            scope.update(keys)  # Even rejected openings and forced passes are protected.
            if keys & blocked:
                reason = "historical"
            elif keys & earlier:
                reason = "earlier_split"
            else:
                reason = "kept"
            counts[reason] += 1
            records.append(dict(row, root=root, successors=successors, status=reason))
        result[part] = dict(records=records, counts=dict(counts), sha256=digest(records))
        earlier.update(scope)
    return dict(schema=VERSION, namespace=namespace, exclusions_sha256=digest(excluded),
                partitions=result, raw_sha256=digest(sorted(earlier)))


def development_rows(manifest, expected_sha256, partition):
    """Expose retained development rows only after checking an external freeze."""
    if partition not in ("train", "validation"):
        raise ValueError("Sealed partition")
    if manifest["schema"] != VERSION or digest(manifest) != expected_sha256:
        raise ValueError("Unverified split manifest")
    return [r for r in manifest["partitions"][partition]["records"] if r["status"] == "kept"]
