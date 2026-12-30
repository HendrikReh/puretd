"""Game-indexed development banks and reproducible suite partition intake."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from backgammon_engine import get_legal_plays, switch_turn
from encoding import CubePerspective, get_encoder
from tools.suite_games import PARTS, digest, freeze, root_state


def game_index(enc, lengths, attempted, discarded):
    """Keep empty intervals for discards. Identical trajectories share a group across files."""
    offsets = np.cumsum([0, *lengths], dtype=np.int64)
    if len(lengths) != attempted or lengths.count(0) != discarded or offsets[-1] != len(enc):
        raise ValueError("Inconsistent game boundaries")
    ids = [hashlib.sha256(np.ascontiguousarray(enc[i:j], dtype="<f4")).hexdigest()
           for i, j in zip(offsets[:-1], offsets[1:], strict=True)]
    return {"game_offsets": offsets, "game_ids": np.asarray(ids, dtype="S64")}


def split_arguments(parser):
    parser.add_argument("--split-manifest", type=Path, help="frozen suite-games-v1 JSON")
    parser.add_argument("--split-sha256", help="canonical SHA-256 from the independent run plan")
    parser.add_argument("--protected", type=Path, help="JSON array of historical canonical IDs")


def read_split(args):
    inputs = (args.split_manifest, args.split_sha256, args.protected)
    if all(value is None for value in inputs):
        return None
    if not all(inputs):
        raise ValueError("Require --split-manifest, --split-sha256 and --protected together")
    manifest = json.loads(args.split_manifest.read_text())
    catalogue = json.loads(args.protected.read_text())
    if not isinstance(catalogue, list) or digest(manifest) != args.split_sha256:
        raise ValueError("Unverified split or invalid catalogue")
    rows = [{k: v for k, v in row.items() if k not in ("root", "successors", "status")}
            for part in PARTS for row in manifest["partitions"][part]["records"]]
    if digest(freeze(rows, manifest["namespace"], catalogue)) != args.split_sha256:
        raise ValueError("Cannot reproduce legal successors, assignments or protected catalogue")
    return manifest


def _features(row, mode, kind):
    """The parent is on roll. Legal children already have the opponent on roll."""
    state = root_state(row["board"])
    cubeful = mode == "cubeful-money"
    encoder = get_encoder("cubeful_perspective196" if cubeful else "perspective196")
    if mode == "dmp":
        if tuple(row["away"]) != (1, 1):
            raise ValueError("DMP requires both players one away")
    elif any(row["away"]):
        raise ValueError("Match scores require a match-aware encoder")
    owner = {"centered": CubePerspective.CENTERED, "player": CubePerspective.MINE,
             "opponent": CubePerspective.THEIRS}[row["owner"]]
    can_offer = owner != CubePerspective.THEIRS and row["cube"] < 64
    if kind == "roots":
        yield encoder.encode(state, owner, False) if cubeful else encoder.encode(state)
        return
    if kind != "siblings":
        raise ValueError("Unknown frozen row kind")
    if cubeful and can_offer:
        yield encoder.encode(state, owner, False)
        yield encoder.encode(state, CubePerspective.THEIRS, False)
        yield encoder.encode(state, owner, True)
    plays = get_legal_plays(state, tuple(row["dice"]))
    if not plays:
        plays = [(None, switch_turn(state))]
    other = (CubePerspective.CENTERED, CubePerspective.THEIRS, CubePerspective.MINE)[owner]
    for _, child in plays:
        if not child.is_game_over():
            yield (encoder.encode(child, other, other != CubePerspective.THEIRS and row["cube"] < 64)
                   if cubeful else encoder.encode(child))


def frozen_rows(manifest, mode, kind):
    """Derive rows only after the raw, preassigned games passed the audit."""
    for part in ("train", "validation"):
        for row in manifest["partitions"][part]["records"]:
            if row["status"] == "kept":
                turn = digest(row)
                for features in _features(row, mode, kind):
                    yield part, (row["source"], row["game"]), turn, features


def prepare(manifest, mode, kind, output):
    rows = list(frozen_rows(manifest, mode, kind))
    if not rows:
        raise ValueError("No development rows")
    with Path(output).open("xb") as stream:
        np.savez(stream, enc=np.stack([r[3] for r in rows]), game_mode=mode,
                 split_sha256=digest(manifest), row_kind=kind,
                 turn_ids=np.array([r[2] for r in rows], dtype="S64"))


def _board_ids(x, indices=None):
    """Drop cube context and canonicalize 196-feature perspectives in bounded batches."""
    size = len(x) if indices is None else len(indices)
    for i in range(0, size, 8192):
        batch = slice(i, i + 8192) if indices is None else indices[i:i + 8192]
        blocks = x[batch, :196].reshape(-1, 2, 98)
        points = blocks[:, :, :96].reshape(-1, 2, 24, 4)
        counts = points.sum(axis=3) + points[:, :, :, 3]
        signed = np.rint(counts[:, 0] - counts[:, 1]).astype(np.int8)
        bars = np.rint(blocks[:, :, 96] * 2).astype(np.int8)
        boards = np.column_stack((bars[:, 1], signed, bars[:, 0]))
        flipped = boards[:, ::-1].copy()
        flipped[:, 1:25] *= -1
        # Match suite_splits.key's signed order before packing into bytes.
        rows = np.arange(len(boards))
        first = (boards != flipped).argmax(axis=1)
        reverse = boards[rows, first] > flipped[rows, first]
        boards[reverse] = flipped[reverse]
        yield from map(bytes, boards)


def _grouped(x, groups, fraction, seed):
    unique = sorted(set(groups), key=lambda k: digest([seed, k.decode("ascii")]))
    n = min(len(unique) - 1, max(1, round(len(unique) * fraction))) if fraction else 0
    validation = set(unique[:n])
    mask = np.fromiter((group in validation for group in groups), bool, len(groups))
    vi, ti = np.flatnonzero(mask), np.flatnonzero(~mask)
    if len(vi):
        protected = set(_board_ids(x, vi))
        keep = np.fromiter((b not in protected for b in _board_ids(x, ti)), bool, len(ti))
        ti = ti[keep]
    return vi, ti


class BankSplit:
    """Resolve all banks together before teacher queries or device transfers."""

    def __init__(self, manifest):
        self.manifest = manifest
        self.groups = []
        self.parts = []
        self.turns = []
        self.mode = None
        self.legacy = False
        self.seen = set()
        self.expected = {}

    def add(self, data, x, mode):
        if self.manifest is not None:
            if mode not in ("cubeless-money", "cubeful-money", "cubeless-prob5", "dmp"):
                raise ValueError("Missing or unsupported frozen bank mode")
            if not {"turn_ids", "split_sha256", "row_kind"} <= set(data.files):
                raise ValueError("Missing frozen game provenance")
            if str(data["split_sha256"]) != digest(self.manifest):
                raise ValueError("Wrong bank split")
            if self.mode is not None and self.mode != mode:
                raise ValueError("Mixed frozen bank modes")
            self.mode = mode
            kind = str(data["row_kind"])
            if (mode, kind) not in self.expected:
                self.expected[mode, kind] = {
                    (turn.encode(), hashlib.sha256(features).digest()): (part, game)
                    for part, game, turn, features in frozen_rows(self.manifest, mode, kind)}
            expected = self.expected[mode, kind]
            turns = data["turn_ids"]
            if turns.shape != (len(x),) or turns.dtype.kind != "S":
                raise ValueError("Invalid turn identities")
            for turn, features in zip(turns, x, strict=True):
                key = (bytes(turn), hashlib.sha256(features.tobytes()).digest())
                if key not in expected or key in self.seen:
                    raise ValueError("Unverified or duplicate derived row")
                self.seen.add(key)
                part, game = expected[key]
                self.groups.append(game)
                self.turns.append(bytes(turn))
                self.parts.append(part)
        elif {"split_sha256", "turn_ids", "row_kind"} & set(data.files):
            raise ValueError("Frozen banks require the external split and catalogue")
        elif {"game_ids", "game_offsets"} & set(data.files):
            if not {"game_ids", "game_offsets"} <= set(data.files):
                raise ValueError("Incomplete game provenance")
            ids, offsets = data["game_ids"], data["game_offsets"]
            if (ids.ndim != 1 or offsets.dtype.kind != "i" or offsets.shape != (len(ids)+1,)
                    or offsets[0] != 0 or offsets[-1] != len(x) or np.any(offsets[1:] < offsets[:-1])):
                raise ValueError("Invalid game boundaries")
            lengths = np.diff(offsets).tolist()
            index = game_index(x, lengths, len(ids), lengths.count(0))
            if not np.array_equal(index["game_ids"], ids):
                raise ValueError("Game identity does not match rows")
            for game, length in zip(ids, lengths, strict=True):
                self.groups.extend([bytes(game)] * length)
        else:
            self.legacy = True

    def check_lineage(self, split_report, args, resume_state, student, teacher, valid):
        if not self.manifest:
            return
        # A plain checkpoint supplies weights only. Its history can include
        # validation games even when the new bank has exact membership.
        if resume_state is not None:
            previous = (resume_state.get("train_params") or {}).get("bank_split") or {}
            unverified = previous.get("status") == "unverified-warm-start"
        elif args.resume:
            previous = (getattr(student, "_train_params", None) or {}).get("bank_split") or {}
            unverified = (previous.get("status") != "verified-split"
                          or previous.get("manifest_sha256") != split_report["manifest_sha256"])
        else:
            unverified = bool(args.init_from)
        if unverified:
            split_report["status"] = "unverified-warm-start"
        if self.mode == "cubeful-money" and not args.use_bank_targets:
            # The encoder has no Jacoby bit. A fixed teacher cannot switch
            # scoring rules across otherwise identical rows.
            rules = {row["jacoby"] for part in ("train", "validation")
                     for row in self.manifest["partitions"][part]["records"]
                     if row["status"] == "kept" and (part == "train" or len(valid))}
            teacher_rule = (getattr(teacher, "_train_params", None) or {}).get("jacoby")
            if len(rules) != 1 or teacher_rule is not next(iter(rules)):
                raise ValueError("Frozen cubeful rows require a matching Jacoby teacher or bank targets")

    def indices(self, x, fraction, seed):
        report = {}
        if self.manifest is not None:
            if any(not self.seen.issuperset(expected) for expected in self.expected.values()):
                raise ValueError("Incomplete frozen bank across input files")
            status = "verified-split"
            vi = np.flatnonzero(np.array(self.parts) == "validation")
            ti = np.flatnonzero(np.array(self.parts) == "train")
            if not fraction:
                vi = vi[:0]
            elif not len(vi):
                raise ValueError("No verified validation rows")
            report["mode"] = self.mode
            report["manifest_sha256"] = digest(self.manifest)
            report["choices"] = {p: self.manifest["partitions"][p]["counts"] for p in PARTS}
        elif self.legacy:
            if self.groups:
                raise ValueError("Cannot mix ungrouped and game-indexed banks")
            status = "unvalidated-legacy"
            # Retain the old diagnostic sample. Never describe it as independent.
            order = np.random.default_rng(seed).permutation(len(x))
            n = int(fraction * len(x))
            vi, ti = order[:n], order[n:]
        else:
            status = "grouped-development"
            vi, ti = _grouped(x, self.groups, fraction, seed)
        if not len(ti):
            raise ValueError("No training rows after exclusions")
        excluded = len(x) - len(vi) - len(ti)
        reasons = {}
        if excluded:
            reasons["validation_disabled" if not fraction else "board_overlap"] = excluded
        report.update(status=status, excluded_rows=excluded, reasons=reasons)
        for name, indices in (("train", ti), ("validation", vi)):
            games = len({self.groups[i] for i in indices}) if self.groups else None
            report[name] = dict(rows=len(indices), games=games)
        return vi, ti, report


def main():
    parser = argparse.ArgumentParser(description="Prepare frozen development positions for distill")
    split_arguments(parser)
    parser.add_argument("--mode", choices=("cubeless-money", "cubeful-money", "cubeless-prob5", "dmp"),
                        required=True)
    parser.add_argument("--kind", choices=("roots", "siblings"), required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    manifest = read_split(args)
    if manifest is None:
        parser.error("A frozen split is required")
    prepare(manifest, args.mode, args.kind, args.out)


if __name__ == "__main__":
    main()
