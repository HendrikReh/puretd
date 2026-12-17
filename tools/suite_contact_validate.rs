// SPDX-License-Identifier: MPL-2.0
//! Full-list native selection. Inputs are authenticated, ordered development boards.
use neongammon_engine::board::{check_game_over, flip, validate_board};
use neongammon_engine::encoding::tesauro_inputs;
use neongammon_engine::nn::compute_equity;
use neongammon_engine::{Board, GameResult};
use puretd_nn::{EvalScratch, Model, flip_prob5, prob5_clamp};
use serde::Deserialize;
use std::io::{self, BufRead, BufWriter, Write};

#[derive(Deserialize)]
struct Row {
    candidates: Vec<Board>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("Missing BGNV path")?;
    let model = Model::from_bytes(&std::fs::read(path)?)?;
    if !model.is_wide_match_model() {
        return Err("Expected 5L-Wide Prob5".into());
    }
    let mut scratch = EvalScratch::new(&model);
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let row: Row = serde_json::from_str(&line?)?;
        let plays = row.candidates;
        if plays.len() < 2 || !plays.windows(2).all(|p| p[0] < p[1]) {
            return Err("Missing or reordered validation plays".into());
        }
        let mut inputs = Vec::new();
        let mut scores = Vec::new();
        for b in &plays {
            validate_board(b)?;
            match check_game_over(b) {
                GameResult::NotOver => inputs.extend_from_slice(&tesauro_inputs(&flip(b))),
                result => scores.push(f64::from(result as i32)),
            }
        }
        if scores.is_empty() {
            let mut rows = vec![[0.0; 5]; plays.len()];
            model.forward_match_batch(&inputs, rows.as_flattened_mut(), &mut scratch);
            for p in rows {
                if !p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)) {
                    return Err("Invalid validation probabilities".into());
                }
                // Same move and tie conventions as the pinned stage12_lab prob5 path.
                scores.push(compute_equity(&flip_prob5(prob5_clamp(p))));
                for v in p {
                    out.write_all(&v.to_le_bytes())?;
                }
            }
        } else if !inputs.is_empty() {
            return Err("Mixed terminal validation row".into());
        }
        let best = (0..scores.len())
            .reduce(|a, b| if scores[b] > scores[a] { b } else { a })
            .ok_or("No plays")?;
        out.write_all(&(best as u32).to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}
