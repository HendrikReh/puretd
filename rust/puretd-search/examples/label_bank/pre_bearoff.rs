//! Generate difficult contact positions independently of the evaluation boards.
//! Positions are constructed starts, not samples from natural game frequencies.
use super::*;

pub(super) const VERSION: &str = "single-runner-170-200-v1";

fn start(rng: &mut SplitMix64) -> BoardState {
    let mut b = BoardState {
        points: [0; 24],
        bar: [0; 2],
        off: [0; 2],
        turn: WHITE,
    };
    // Black has one runner behind White's blockade. Stack the other fourteen
    // on two or three home points while the runner prevents bearing off.
    let width = 2 + rng.bounded(2);
    let home = 24 - width;
    for _ in 0..14 {
        b.points[home + rng.bounded(width)] -= 1;
    }
    let first = 9 + rng.bounded(home - 6 - 9 + 1);
    let runner = 1 + rng.bounded(first - 1);
    b.points[runner] = -1;
    let made = 4 + rng.bounded(3);
    let mut occupied = 0;
    while occupied < made {
        let p = first + rng.bounded(6);
        if b.points[p] == 0 {
            b.points[p] = 2;
            occupied += 1;
        }
    }
    // Distribute the spare checkers on or just ahead of the blockade.
    for _ in 2 * made..15 {
        let mut p = first - 5 + rng.bounded(11);
        if p == runner {
            p = first + rng.bounded(6);
        }
        b.points[p] += 1;
    }
    b
}

fn band(board: &BoardState) -> Option<usize> {
    let deficit = white_pip_gap(board);
    if board.turn != WHITE || board.off != [0, 0] || deficit < 170 {
        return None;
    }
    Some(usize::from(deficit >= 200))
}

pub(super) fn mine(engine: &Engine, target: usize, seed: u64) -> Result<MinedBank, String> {
    let mut rng = SplitMix64::new(seed);
    let mut scratch = engine.new_scratch();
    let mut bank = MinedBank {
        broad: Vec::new(),
        hard: Vec::with_capacity(target),
        rivals: Vec::with_capacity(2 * target),
        games_played: 0,
        interrupted: false,
    };
    let mut remaining = [target / 2, target - target / 2];
    let mut seen = HashSet::new();
    while bank.hard.len() < target {
        if stop_requested() {
            bank.interrupted = true;
            break;
        }
        if bank.games_played >= 500 * target {
            return Err(format!(
                "insufficient constructed roots, missing {remaining:?}"
            ));
        }
        bank.games_played += 1;
        let board = start(&mut rng);
        let Some(i) = band(&board) else {
            continue;
        };
        if remaining[i] == 0 {
            continue;
        }
        let moves = engine
            .analyze_moves(&board, rng.roll_dice(), None, 0, &mut scratch)
            .map_err(|e| format!("pre-bearoff choices: {e}"))?;
        if moves.len() < 3 {
            continue;
        }
        // Cover both near misses and moves that the usual root filter can discard.
        let hi = moves.len().min(24);
        let index = if hi > 8 && rng.bounded(2) == 1 {
            8 + rng.bounded(hi - 8)
        } else {
            2 + rng.bounded(hi.min(8) - 2)
        };
        let boards = [
            board,
            moves[0].play.resulting_state,
            moves[index].play.resulting_state,
        ];
        let keys = boards.map(|b| CacheKey::pack_board(&b));
        if keys[1] == keys[2] || keys.iter().any(|k| seen.contains(k)) {
            continue;
        }
        seen.extend(keys);
        remaining[i] -= 1;
        for (j, b) in boards.into_iter().enumerate() {
            let item = MinedItem {
                board: b,
                cube: None,
                kind: if j == 0 {
                    LabelKind::HardContact
                } else {
                    LabelKind::RivalCandidate
                },
                is_cube_action: false,
                weight: 1.0,
            };
            if j == 0 {
                bank.hard.push(item);
            } else {
                bank.rivals.push(item);
            }
        }
    }
    Ok(bank)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generated_starts_are_intact_and_cover_both_bands() {
        let mut rng = SplitMix64::new(840100);
        let mut counts = [0; 2];
        for _ in 0..512 {
            let b = start(&mut rng);
            assert_eq!(b.points.iter().map(|&v| v.max(0)).sum::<i32>(), 15);
            assert_eq!(b.points.iter().map(|&v| (-v).max(0)).sum::<i32>(), 15);
            assert!(has_blockade(&b));
            assert_eq!(b.off, [0; 2]);
            assert_eq!(b.bar, [0; 2]);
            if let Some(i) = band(&b) {
                counts[i] += 1;
            }
        }
        assert!(counts.into_iter().all(|n| n > 10));
    }

    #[test]
    fn pre_bearoff_rejects_mixed_modes() {
        let base = [
            "label_bank",
            "--mode",
            "prob5",
            "--model",
            "m",
            "--out",
            "x",
            "--broad-positions",
            "0",
            "--pre-bearoff",
        ];
        let args =
            |extra: &[&str]| parse_argv(base.iter().chain(extra).map(|s| s.to_string()).collect());
        assert!(args(&[]).unwrap().pre_bearoff);
        for flags in [
            &["--extreme-contact"][..],
            &["--include-siblings"],
            &["--mode", "cubeful"],
            &["--broad-positions", "1"],
            &["--hard-positions", "0"],
        ] {
            assert!(args(flags).is_err());
        }
    }

    #[test]
    fn paired_samples_replay_with_disjoint_triples() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../local-exports/cubeless_prob5_512_512_256_256.bin");
        if !path.is_file() {
            eprintln!("skipping: export the default Prob5 model first");
            return;
        }
        let engine = Engine::from_model(Arc::new(Model::load(&path).unwrap()), EngineMode::Prob5)
            .unwrap()
            .with_threads(1);
        let mine_keys = || {
            let b = mine(&engine, 20, 99123).unwrap();
            assert_eq!(b.hard.len(), 20);
            assert_eq!(b.rivals.len(), 40);
            for i in [0, 1] {
                assert_eq!(
                    b.hard.iter().filter(|x| band(&x.board) == Some(i)).count(),
                    10
                );
            }
            assert!(b
                .rivals
                .iter()
                .all(|x| x.board.turn != WHITE && x.board.off == [0, 0]));
            b.hard
                .iter()
                .chain(&b.rivals)
                .map(|x| CacheKey::pack_board(&x.board))
                .collect::<Vec<_>>()
        };
        let a = mine_keys();
        assert_eq!(a, mine_keys());
        assert_eq!(a.into_iter().collect::<HashSet<_>>().len(), 60);
    }
}
