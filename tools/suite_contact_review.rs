// SPDX-License-Identifier: MPL-2.0
//! Internal Stage 11R review of a teacher move and a parent move on common dice.
use neongammon_engine::{Assets, Board, RolloutConfig, RolloutControl};
use serde::Deserialize;
use std::io::{self, BufRead};
use std::path::Path;

#[derive(Deserialize)]
struct Pair {
    expert: Board,
    parent: Board,
    seeds: Vec<u32>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("Expected the pinned assets directory")?;
    let engine = Assets::load(Path::new(&path))?.engine(false);
    for line in io::stdin().lock().lines() {
        let pair: Pair = serde_json::from_str(&line?)?;
        if pair.seeds.len() != 18 || pair.expert == pair.parent {
            return Err("Invalid review pair".into());
        }
        let mut blocks = Vec::new();
        for seed in pair.seeds {
            let config = RolloutConfig {
                seed,
                trials: 36,
                truncation_depth: 10,
                decision_ply: 1,
                truncation_ply: 1,
                variance_reduction: true,
                cubeful_trial_moves: false,
                threads: 1,
                ..RolloutConfig::default()
            };
            // Both boards remain in the original mover's orientation. Each
            // invocation regenerates the same stratified dice from this seed.
            let score = |b: &Board| {
                engine
                    .rollout_post_move(b, None, &config, &RolloutControl::default())
                    .map(|r| r.cubeless_equity)
            };
            blocks.push((seed, score(&pair.expert)?, score(&pair.parent)?));
        }
        println!("{}", serde_json::to_string(&blocks)?);
    }
    Ok(())
}
