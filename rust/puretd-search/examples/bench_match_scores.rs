//! Score Prob5 match choices against a fixed, distinct rollout engine.
//! bench_match_scores MODEL.bin --latency
//! bench_match_scores MODEL.bin --profile [COUNT]
//! bench_match_scores MODEL.bin REFEREE.bin PAIRS_PER_SCORE [X] [OFFSET]
//! One pair consists of a contact decision and a race. Output is JSON Lines.
use std::{env, fs, path::PathBuf, sync::Arc, time::Instant};

use puretd_search::{
    AnalysisPreset, BearoffStore, CancelToken, Engine, MatchContext, MatchCubeOwner, RolloutConfig,
    RolloutPreset, SearchConfig,
};
use puretd_sys::{BoardState, Play};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Pool {
    positions: Vec<Position>,
}

#[derive(Deserialize)]
struct Position {
    points: [i32; 24],
    bar: [i32; 2],
    off: [i32; 2],
    turn: i32,
    dice: [i32; 2],
}

impl Position {
    fn board(&self) -> BoardState {
        BoardState {
            points: self.points,
            bar: self.bar,
            off: self.off,
            turn: self.turn,
        }
    }

    fn race(&self) -> bool {
        self.bar == [0, 0]
            && matches!((self.points.iter().rposition(|&n| n>0),
            self.points.iter().position(|&n| n<0)), (Some(w),Some(b)) if w < b)
    }
}

fn open(path: &str, store: &Arc<BearoffStore>, x: Option<f64>) -> Engine {
    let engine = Engine::open_janowski(path)
        .expect("Prob5 model")
        .with_bearoff(store.clone())
        .with_cache_mb(32)
        .with_threads(10);
    if let Some(x) = x {
        let config = SearchConfig {
            janowski_x: x,
            ..*engine.config()
        };
        engine.with_config(config).expect("Janowski configuration")
    } else {
        engine
    }
}

fn latency(engine: &Engine, pool: &[Position]) {
    let score = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);
    // Warm up, then reproduce the cold-cache 20-position phase 4 latency test.
    for (i, p) in pool.iter().take(1).chain(pool.iter().take(20)).enumerate() {
        let b = p.board();
        engine.clear_cache();
        let start = Instant::now();
        let moves = engine
            .analyze_match_moves(
                &b,
                (p.dice[0], p.dice[1]),
                score,
                AnalysisPreset::Analysis2Ply,
            )
            .unwrap();
        let moves_ms = start.elapsed().as_secs_f64() * 1000.;
        engine.clear_cache();
        let start = Instant::now();
        engine
            .analyze_match_cube(&b, score, AnalysisPreset::Analysis2Ply)
            .unwrap();
        let cube_ms = start.elapsed().as_secs_f64() * 1000.;
        if i > 0 {
            println!(
                "{}",
                json!({"index":i-1,"moves_ms":moves_ms,"cube_ms":cube_ms,
                    "best":moves.first().map(|m| m.index)})
            );
        }
    }
}

/// Time both screening passes and retain the complete ordered result for
/// bitwise comparisons between builds. Serialization is outside the timer.
fn profile(engine: &Engine, pool: &[Position]) -> Result<(), Box<dyn std::error::Error>> {
    let score = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);
    for (index, p) in pool.iter().enumerate() {
        engine.clear_cache();
        let mut first = None;
        let start = Instant::now();
        let moves = engine.analyze_match_moves_streaming(
            &p.board(),
            (p.dice[0], p.dice[1]),
            score,
            AnalysisPreset::Analysis2Ply,
            &CancelToken::new(),
            |update| {
                if update.depth == 1 {
                    first = Some(start.elapsed());
                }
            },
        )?;
        let elapsed = start.elapsed();
        let screen = first.expect("1-ply progress");
        let ranked: Vec<_> = moves
            .iter()
            .map(|m| (m.index, m.depth, m.mwc.to_bits()))
            .collect();
        println!(
            "{}",
            json!({"index":index, "dice":p.dice, "legal":moves.len(),
            "deep":moves.iter().filter(|m| m.depth==2).count(),
            "screen_ms":screen.as_secs_f64()*1000.0, "search_ms":(elapsed-screen).as_secs_f64()*1000.0,
            "ranked":ranked})
        );
    }
    Ok(())
}

fn losses(nd: f64, dt: f64, dp: f64, offer: bool, take: bool) -> (f64, Option<f64>) {
    let doubled = dt.min(dp);
    let loss = nd.max(doubled) - if offer { doubled } else { nd };
    (
        loss,
        (doubled > nd).then_some((if take { dt } else { dp }) - doubled),
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if !(args.len() == 2 && matches!(args[1].as_str(), "--latency" | "--profile")
        || (3..=5).contains(&args.len()))
    {
        return Err(
            "MODEL.bin --latency | MODEL.bin --profile [COUNT] | MODEL.bin REFEREE.bin PAIRS_PER_SCORE [X] [OFFSET]".into(),
        );
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let store = Arc::new(BearoffStore::open(
        root.join("local-exports/bg_bearoff_c.bin"),
    )?);
    let pool: Pool = serde_json::from_slice(&fs::read(
        root.join("experiments/benchmarks/fixedpool_positions.json"),
    )?)?;
    let baseline = open(&args[0], &store, None);
    if args[1] == "--profile" {
        let count = args
            .get(2)
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or(20);
        if args.len() > 3 || !(1..=pool.positions.len()).contains(&count) {
            return Err("expected --profile [COUNT] within the fixed pool".into());
        }
        return profile(&baseline, &pool.positions[..count]);
    }
    if args[1] == "--latency" {
        latency(&baseline, &pool.positions);
        return Ok(());
    }
    let n: usize = args[2].parse()?;
    let x = args.get(3).map(|s| s.parse::<f64>()).transpose()?;
    let offset = args
        .get(4)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    if n == 0
        || x.is_some_and(|v| !(0.0..=1.0).contains(&v))
        || fs::read(&args[0])? == fs::read(&args[1])?
    {
        return Err("need distinct weights, positive pair count and X in [0,1]".into());
    }
    let referee = open(&args[1], &store, None);
    let mut engines = vec![baseline];
    if let Some(other) = x {
        engines.push(open(&args[0], &store, Some(other)));
    }
    let cancel = CancelToken::new();
    let centered = MatchCubeOwner::Centered;
    let scores = [
        ("5a-3a", MatchContext::new(5, 3, 1, centered, false)),
        ("DMP", MatchContext::dmp()),
        ("Crawford", MatchContext::new(1, 3, 1, centered, true)),
        ("post-Crawford", MatchContext::new(2, 1, 1, centered, false)),
        ("gammon-go", MatchContext::new(2, 1, 1, centered, true)),
        ("gammon-save", MatchContext::new(1, 2, 1, centered, true)),
    ];
    for race in [false, true] {
        let mut positions = pool
            .positions
            .iter()
            .enumerate()
            .filter(|(_, p)| p.race() == race)
            .skip(offset);
        for (score, ctx) in scores {
            for _ in 0..n {
                let (index, p) = positions.next().ok_or("pool exhausted")?;
                let b = p.board();
                let dice = (p.dice[0], p.dice[1]);
                let cfg = RolloutConfig {
                    seed: 20261214 + index as u64,
                    ..RolloutConfig::from_preset(RolloutPreset::Fast)
                };
                let mut picks = Vec::new();
                let mut candidates: Vec<Play> = Vec::new();
                for e in &engines {
                    let direct = e.analyze_match_moves_at_depth(&b, dice, ctx, 0)?;
                    let deep =
                        e.analyze_match_moves(&b, dice, ctx, AnalysisPreset::Analysis2Ply)?;
                    for (depth, moves) in [(0, direct), (2, deep)] {
                        if let Some(m) = moves.first() {
                            picks.push((e.config().janowski_x, depth, m.state));
                            if !candidates.iter().any(|c| c.resulting_state == m.state) {
                                candidates.push(m.play);
                            }
                        }
                    }
                }
                // Compare the union of each engine's picks and the referee's best two.
                for m in referee
                    .analyze_match_moves(&b, dice, ctx, AnalysisPreset::Analysis2Ply)?
                    .iter()
                    .take(2)
                {
                    if !candidates.iter().any(|c| c.resulting_state == m.state) {
                        candidates.push(m.play);
                    }
                }
                if candidates.len() > 1 {
                    let r =
                        referee.rollout_match_moves(&b, ctx, &candidates, &cfg, &cancel, |_| {})?;
                    let best = r
                        .candidates
                        .iter()
                        .map(|m| m.stats.mean)
                        .fold(f64::NEG_INFINITY, f64::max);
                    for (x, depth, pick) in picks {
                        let found = r
                            .candidates
                            .iter()
                            .find(|m| candidates[m.index].resulting_state == pick)
                            .unwrap();
                        println!(
                            "{}",
                            json!({"index":index,"race":race,"score":score,"x":x,"depth":depth,
                            "kind":"checker","loss_mwc":best-found.stats.mean,"pick":found.index,"trials":r.completed_trials})
                        );
                    }
                }
                if ctx.can_offer() {
                    let r = referee.rollout_match_cube(&b, ctx, &cfg, &cancel, |_| {})?;
                    for e in &engines {
                        for depth in [0, 2] {
                            let d = e.analyze_match_cube_at_depth(&b, ctx, depth)?;
                            let (offer, take) = losses(
                                r.no_double.mean,
                                r.double_take.mean,
                                r.drop_value,
                                d.offer_double,
                                d.take,
                            );
                            for (kind, loss) in [("offer", Some(offer)), ("take", take)] {
                                if let Some(loss) = loss {
                                    println!(
                                        "{}",
                                        json!({"index":index,"race":race,"score":score,"x":e.config().janowski_x,
                                        "depth":depth,"kind":kind,"loss_mwc":loss,"trials":r.completed_trials})
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn race_requires_separated_checkers_and_both_bars_empty() {
    let mut p = Position {
        points: [0; 24],
        bar: [0; 2],
        off: [0; 2],
        turn: 0,
        dice: [2, 1],
    };
    p.points[0] = 15;
    p.points[23] = -15;
    assert!(p.race());
    p.bar[1] = 1;
    assert!(!p.race());
    p.bar[1] = 0;
    p.points.swap(0, 23);
    assert!(!p.race());
}

#[test]
fn response_is_graded_only_when_reference_doubles() {
    assert_eq!(losses(0.5, 0.75, 0.625, false, true), (0.125, Some(0.125)));
    assert_eq!(losses(0.75, 0.5, 0.625, true, false), (0.25, None));
}
