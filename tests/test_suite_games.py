"""Adversarial suite-games-v1 examples, independent of production banks."""

import json
from pathlib import Path

import pytest

from tools.suite_games import development_rows, digest, freeze, identities
from tools.suite_splits import flip

FIXTURE = Path(__file__).parents[1] / "experiments/suite/synthetic-games-v1.json"


def example(name, part, points=(5, 6)):
    board = [0] * 26
    board[24] = board[23] = -2
    for i in points:
        board[i] += 1
    return dict(source="synthetic", game=name, trajectory=name, group=name,
                partition=part, turn=0, board=board, dice=[2, 1], actor=0,
                away=[0, 0], cube=1, owner="centered", jacoby=True, crawford=False)


def examples():
    return [example("a", "test"), example("b", "validation", (10, 11)),
            example("c", "train", (18, 19)), example("d", "train"),
            example("e", "test", (25,))]


def test_frozen_interchange():
    manifest = freeze(examples(), "fixture-1")
    assert manifest == freeze(reversed(examples()), "fixture-1")
    assert manifest == json.loads(FIXTURE.read_text())
    assert manifest["partitions"]["train"]["counts"] == {"kept": 1, "earlier_split": 1}
    expected = digest(manifest)
    assert [r["game"] for r in development_rows(manifest, expected, "train")] == ["c"]
    with pytest.raises(ValueError, match="Sealed"):
        development_rows(manifest, expected, "test")
    manifest["partitions"]["train"]["records"][0]["actor"] = 1
    with pytest.raises(ValueError, match="Unverified"):
        development_rows(manifest, expected, "train")


@pytest.mark.parametrize("field", ["game", "trajectory", "group"])
def test_split_group_cannot_cross(field):
    a, b = examples()[:2]
    b[field] = a[field]
    with pytest.raises(ValueError, match=field):
        freeze([a, b], "x")


def test_forced_pass_mirror_and_protected_sibling():
    forced = examples()[-1]
    root, children = identities(forced["board"], forced["dice"])
    assert children == [root]
    mirrored = dict(example("m", "train"), board=list(flip(forced["board"])), dice=[5, 5])
    assert freeze([forced, mirrored], "x")["partitions"]["train"]["counts"] == {"earlier_split": 1}
    row = examples()[2]
    root, children = identities(row["board"], row["dice"])
    assert len(children) > 1
    manifest = freeze([row], "x", [children[-1]])
    assert manifest["partitions"]["train"]["counts"] == {"historical": 1}
    assert manifest["raw_sha256"] == digest(sorted({root, *children}))


def test_exclude_labels_and_invalid_context():
    for bad in [dict(target=0), dict(away=[1, 0]), dict(cube=3), dict(dice=[7, 1])]:
        with pytest.raises(ValueError):
            freeze([dict(examples()[0], **bad)], "x")


def test_catalogue_rejects_noncanonical_mirror():
    from tools.suite_splits import KEY

    row = examples()[2]
    _, children = identities(row["board"], row["dice"])
    mirrored = KEY.pack(*flip(KEY.unpack(bytes.fromhex(children[0])))).hex()
    assert mirrored != children[0]
    with pytest.raises(ValueError, match="exclusion identity"):
        freeze([row], "x", [mirrored])


def test_terminal_successor_stays_protected_even_when_root_discarded():
    from tools.suite_splits import key

    row = example("finish", "test", (1,))
    terminal = list(row["board"])
    terminal[1] = 0
    root, children = identities(row["board"], row["dice"])
    assert children == [key(terminal).hex()]
    other = example("other", "train", (2,))
    manifest = freeze([row, other], "finish", [root])
    assert manifest["partitions"]["test"]["counts"] == {"historical": 1}
    assert manifest["partitions"]["train"]["counts"] == {"earlier_split": 1}
