//! Native 14-core Apple Silicon Rust Expert Iteration (ExIt) Position Miner & Labeler.
//!
//! Mines diverse self-play positions (broad checker/cube, hard contact/backgame/borderline-cube,
//! and up to 2 rival top-candidate boards) using a BGNV v2 teacher model, labeling them in parallel
//! with:
//!
//! - Broad positions: 2-ply expectimax `W(s,c,2)` / `V(s,c,2)` (upgraded to `Analysis3PlyCube`
//!   on borderline cube decisions where `|v_dt - v_nd| < 0.15` or `|v_dt - 1.0| < 0.15`), or
//!   `value_2ply_prob5` for `prob5` models.
//! - Hard + rival positions: truncated cubeful variance-reduced rollouts (`rollout_position` /
//!   `rollout_cube`), weighted by `--hard-weight`.
//!
//! Supports bulletproof interruption & resume (`SIGINT`/`SIGTERM` graceful flush to
//! `<out>.partial.npz`, periodic checkpoints in `<out>.partial.shards`, and exact resume via
//! `--resume`). Writes a standard uncompressed `.npz` archive (ZIP STORE + NumPy NPY v1.0,
//! zero extra crates) containing `x.npy`, `tgt.npy`, `w.npy`, `tag.npy`, and `meta.npy`, plus
//! optional structured JSONL telemetry (`--metrics-log` or `BG_METRICS_LOG`).

#[path = "label_bank/pre_bearoff.rs"]
mod pre_bearoff;

use std::cell::UnsafeCell;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use puretd_nn::{EngineKind, Model, BASE_FEATURES_196};
use puretd_search::leaves::clamp_cubeful_leaf_board;
use puretd_search::{
    build_all_core_pool, encode_board_196, fold_money_cube, AnalysisPreset, BearoffLookup,
    BearoffStore, CacheKey, CancelToken, CubeState, Engine, EngineMode, LocalTranspositionCache,
    MoneyRolloutPlan, MoveFilter, RolloutAccumulator, RolloutConfig, SearchConfig, SearchScratch,
    TrialOutcome,
};
use puretd_sys::{BoardState, NUM_FEATURES_196, WHITE};
use rayon::prelude::*;
use serde_json::{json, Value};

const MAX_FEAT_DIM: usize = BASE_FEATURES_196 + 4;
const SHARD_MAGIC: &[u8; 8] = b"PTLBSHD1";
const SHARD_VERSION: u32 = 2;
const TAIL_TRIAL_CHUNK: u32 = 4;

const TAG_BROAD_CHECKER: u8 = 0;
const TAG_BROAD_CUBE: u8 = 1;
const TAG_HARD_CONTACT: u8 = 2;
const TAG_HARD_CUBE: u8 = 3;
const TAG_RIVAL_CANDIDATE: u8 = 4;
const TAG_SIBLING_ANCHOR: u8 = 5;

const MAX_GAME_PLIES: usize = 300;
const BORDERLINE_CUBE_2PLY_MARGIN: f64 = 0.15;
const BORDERLINE_CUBE_MINE_MARGIN: f64 = 0.18;
const EXPLORE_EQUITY_WINDOW: f64 = 0.10;

const DEFAULT_CHECKPOINT_EVERY_BROAD: usize = 500;
const DEFAULT_CHECKPOINT_EVERY_HARD: usize = 25;

// ============================================================================
// Graceful SIGINT / SIGTERM Handler (async-signal-safe AtomicBool)
// ============================================================================

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_stop_signal(_sig: libc::c_int) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    // SAFETY: `handle_stop_signal` only performs an async-signal-safe atomic store.
    unsafe {
        libc::signal(libc::SIGINT, handle_stop_signal as *const () as usize);
        libc::signal(libc::SIGTERM, handle_stop_signal as *const () as usize);
    }
}

#[inline]
fn stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::Relaxed)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum BankMode {
    Cubeful,
    Prob5,
}

impl BankMode {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "cubeful" | "cubeful-money" => Ok(Self::Cubeful),
            "prob5" | "cubeless-prob5" | "cubeless_prob5" => Ok(Self::Prob5),
            other => Err(format!(
                "invalid --mode '{other}' (expected 'cubeful' or 'prob5')"
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Cubeful => "cubeful",
            Self::Prob5 => "prob5",
        }
    }

    fn game_mode_str(self) -> &'static str {
        match self {
            Self::Cubeful => "cubeful-money",
            Self::Prob5 => "cubeless-prob5",
        }
    }

    fn output_mode_str(self) -> &'static str {
        match self {
            Self::Cubeful => "equity",
            Self::Prob5 => "prob5",
        }
    }

    fn feature_dim(self) -> usize {
        match self {
            Self::Cubeful => BASE_FEATURES_196 + 4,
            Self::Prob5 => BASE_FEATURES_196,
        }
    }
}

#[derive(Debug, Clone)]
struct CliArgs {
    model: PathBuf,
    bearoff: Option<PathBuf>,
    bearoff_explicit: bool,
    mode: BankMode,
    broad_positions: usize,
    hard_positions: usize,
    hard_weight: f32,
    rollout_trials: u32,
    rollout_truncate: u16,
    rollout_vr_plies: u16,
    explore_prob: f64,
    trapped_contact: bool,
    extreme_contact: bool,
    pre_bearoff: bool,
    include_siblings: bool,
    sibling_top_k: usize,
    threads: usize,
    seed: u64,
    out: PathBuf,
    metrics_log: Option<PathBuf>,
    resume: bool,
    checkpoint_every_broad: usize,
    checkpoint_every_hard: usize,
    raw_argv: Vec<String>,
}

/// Inputs that determine position order, labels and weights. Thread count, output
/// paths and checkpoint frequency can change without changing the bank.
#[derive(Debug, Clone, serde::Serialize)]
struct CheckpointConfig {
    mode: BankMode,
    seed: u64,
    // Legacy NPZ metadata has only a path. New checkpoints can be relocated.
    #[serde(skip)]
    teacher_path: PathBuf,
    teacher_crc32: u32,
    bearoff_crc32: Option<u32>,
    broad_positions: usize,
    hard_positions: usize,
    hard_weight_bits: u32,
    rollout_trials: u32,
    rollout_truncate: u16,
    rollout_vr_plies: u16,
    explore_prob_bits: u64,
    // Preserve the serialized configuration of existing default banks.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    trapped_contact: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    extreme_sample: Option<(u32, [usize; 4])>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pre_bearoff: Option<&'static str>,
    include_siblings: bool,
    sibling_top_k: usize,
}

impl CheckpointConfig {
    fn new(args: &CliArgs) -> Result<Self, String> {
        // Use the journal's CRC implementation to detect accidental file replacement
        // at the same path. Stream the bearoff database only once per invocation.
        fn checksum(path: &Path) -> Result<u32, String> {
            let mut reader =
                File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            let mut buf = vec![0; 128 * 1024];
            let mut crc = !0u32;
            loop {
                let n = reader
                    .read(&mut buf)
                    .map_err(|e| format!("read {}: {e}", path.display()))?;
                if n == 0 {
                    return Ok(!crc);
                }
                crc = crc32_update(crc, &buf[..n]);
            }
        }
        Ok(Self {
            mode: args.mode,
            seed: args.seed,
            teacher_path: args.model.clone(),
            teacher_crc32: checksum(&args.model)?,
            bearoff_crc32: args
                .bearoff
                .as_deref()
                .filter(|p| p.exists())
                .map(checksum)
                .transpose()?,
            broad_positions: args.broad_positions,
            hard_positions: args.hard_positions,
            hard_weight_bits: args.hard_weight.to_bits(),
            rollout_trials: args.rollout_trials,
            rollout_truncate: args.rollout_truncate,
            rollout_vr_plies: args.rollout_vr_plies,
            explore_prob_bits: args.explore_prob.to_bits(),
            trapped_contact: args.trapped_contact,
            pre_bearoff: args.pre_bearoff.then_some(pre_bearoff::VERSION),
            extreme_sample: args
                .extreme_contact
                .then(|| (EXTREME_MIN_GAP, extreme_quotas(args.hard_positions))),
            include_siblings: args.include_siblings,
            sibling_top_k: args.sibling_top_k,
        })
    }

    fn validate(&self, saved: Value) -> Result<(), String> {
        let expected = json!(self);
        if saved != expected {
            let mut keys = expected
                .as_object()
                .unwrap()
                .keys()
                .filter(|k| saved.get(*k) != expected.get(*k))
                .cloned()
                .collect::<Vec<_>>();
            if let Some(fields) = saved.as_object() {
                keys.extend(
                    fields
                        .keys()
                        .filter(|k| expected.get(*k).is_none())
                        .cloned(),
                );
            }
            let keys = keys.join(", ");
            return Err(format!(
                "incompatible checkpoint ({keys}): restore original inputs or use a new --out"
            ));
        }
        Ok(())
    }
}

fn partial_npz_path(out: &Path) -> PathBuf {
    let mut os = out.as_os_str().to_os_string();
    os.push(".partial.npz");
    PathBuf::from(os)
}

fn partial_shards_path(out: &Path) -> PathBuf {
    let mut os = out.as_os_str().to_os_string();
    os.push(".partial.shards");
    PathBuf::from(os)
}

const EXTREME_MIN_GAP: u32 = 140;

/// Order: trailing/leading on roll with clear bars, then trailing/leading
/// with an occupied bar. The trailing clear-bar group receives the remainder.
fn extreme_quotas(total: usize) -> [usize; 4] {
    let ahead = total / 4;
    let behind_bar = total / 10;
    let ahead_bar = total / 20;
    [
        total - ahead - behind_bar - ahead_bar,
        ahead,
        behind_bar,
        ahead_bar,
    ]
}

fn white_pip_gap(board: &BoardState) -> i32 {
    let mut gap = (board.bar[0] - board.bar[1]) * 25;
    for (i, &v) in board.points.iter().enumerate() {
        gap += v * if v > 0 { i as i32 + 1 } else { 24 - i as i32 };
    }
    gap
}

fn extreme_stratum(board: &BoardState) -> Option<usize> {
    let gap = white_pip_gap(board);
    if gap.unsigned_abs() < EXTREME_MIN_GAP {
        return None;
    }
    let ahead = (gap < 0) == (board.turn == WHITE);
    Some(usize::from(ahead) + 2 * usize::from(board.bar != [0, 0]))
}

/// Combined pip count for both players (higher pip count = longer contact / rollout / search).
#[inline]
fn estimated_pip_count(board: &BoardState) -> u32 {
    let mut pips = (board.bar[0].max(0) as u32 + board.bar[1].max(0) as u32) * 25;
    for (idx, &c) in board.points.iter().enumerate() {
        if c > 0 {
            pips += (c as u32) * (idx as u32 + 1);
        } else if c < 0 {
            pips += ((-c) as u32) * (24 - idx as u32);
        }
    }
    pips
}

fn print_usage() {
    eprintln!(
        "Usage: label_bank --model PATH --mode {{cubeful,prob5}} --out PATH [OPTIONS]\n\
         \n\
         Options:\n\
           --model PATH             BGNV v2 teacher model (.bin)\n\
           --bearoff PATH           Bearoff table file (default: local-exports/bg_bearoff_c.bin; 'none' to disable)\n\
           --mode {{cubeful,prob5}}   Target mode\n\
           --broad-positions N      Number of broad 2-ply/3-ply-cube positions (default: 1000)\n\
           --hard-positions N       Number of hard rollout root positions (default: 200)\n\
           --hard-weight W          Sample weight for hard + rival rollout rows (default: 3.0)\n\
           --rollout-trials T       VR rollout trials per hard/rival position (default: 72)\n\
           --rollout-truncate P     Rollout truncation plies (0 = full game, default: 12)\n\
           --rollout-vr-plies V     Number of opening VR plies (default: 6)\n\
           --explore-prob F         Root top-3 exploration probability (default: 0.12)\n\
           --pre-bearoff           Construct Prob5 roots at 170-199 and 200+ pips behind (hard only)\n\
           --extreme-contact       Trapped Prob5 contacts with a 140+ pip gap, stratified by side and bar\n\
           --trapped-contact       Prob5 hard roots after 12 plies with a blockade and close top two. Roll out both choices\n\
           --include-siblings       On each broad checker turn, label top-K legal moves at 2-ply and anchor remaining siblings at 0-ply\n\
           --sibling-top-k K        Top legal moves per turn labeled at 2-ply with --include-siblings (default: 3)\n\
           --threads N              Worker threads (default: 14)\n\
           --seed U64               Deterministic seed (default: 20261206)\n\
           --out PATH               Output uncompressed .npz path\n\
           --metrics-log PATH       Optional JSONL telemetry log path (or BG_METRICS_LOG env)\n\
           --resume                 Resume from compatible <out>.partial.npz and/or <out>.partial.shards\n\
           --checkpoint-every N     Append to <out>.partial.shards every N items (default: 500 broad / 25 hard; 0 = interrupt-only)"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    parse_argv(env::args().collect())
}

fn parse_argv(raw_argv: Vec<String>) -> Result<CliArgs, String> {
    let mut model: Option<PathBuf> = None;
    let mut bearoff: Option<PathBuf> = Some(PathBuf::from("local-exports/bg_bearoff_c.bin"));
    let mut bearoff_explicit = false;
    let mut mode: Option<BankMode> = None;
    let mut broad_positions: usize = 1000;
    let mut hard_positions: usize = 200;
    let mut hard_weight: f32 = 3.0;
    let mut rollout_trials: u32 = 72;
    let mut rollout_truncate: u16 = 12;
    let mut rollout_vr_plies: u16 = 6;
    let mut explore_prob: f64 = 0.12;
    let mut trapped_contact = false;
    let mut extreme_contact = false;
    let mut pre_bearoff = false;
    let mut include_siblings = false;
    let mut sibling_top_k: usize = 3;
    let mut threads: usize = 14;
    let mut seed: u64 = 20261206;
    let mut out: Option<PathBuf> = None;
    let mut metrics_log: Option<PathBuf> = env::var_os("BG_METRICS_LOG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mut resume = false;
    let mut checkpoint_every_override: Option<usize> = None;

    let mut i = 1usize;
    while i < raw_argv.len() {
        let flag = raw_argv[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            raw_argv
                .get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "--model" => model = Some(PathBuf::from(next_val(&mut i, "--model")?)),
            "--bearoff" => {
                let v = next_val(&mut i, "--bearoff")?;
                bearoff_explicit = true;
                if v.eq_ignore_ascii_case("none") || v.is_empty() {
                    bearoff = None;
                } else {
                    bearoff = Some(PathBuf::from(v));
                }
            }
            "--mode" => mode = Some(BankMode::parse(&next_val(&mut i, "--mode")?)?),
            "--broad-positions" => {
                let v = next_val(&mut i, "--broad-positions")?;
                broad_positions = v
                    .parse()
                    .map_err(|_| format!("invalid --broad-positions '{v}'"))?;
            }
            "--hard-positions" => {
                let v = next_val(&mut i, "--hard-positions")?;
                hard_positions = v
                    .parse()
                    .map_err(|_| format!("invalid --hard-positions '{v}'"))?;
            }
            "--hard-weight" => {
                let v = next_val(&mut i, "--hard-weight")?;
                hard_weight = v
                    .parse()
                    .map_err(|_| format!("invalid --hard-weight '{v}'"))?;
                if !hard_weight.is_finite() || hard_weight <= 0.0 {
                    return Err(format!("--hard-weight must be finite and > 0, got {v}"));
                }
            }
            "--rollout-trials" => {
                let v = next_val(&mut i, "--rollout-trials")?;
                rollout_trials = v
                    .parse()
                    .map_err(|_| format!("invalid --rollout-trials '{v}'"))?;
                if rollout_trials == 0 {
                    return Err("--rollout-trials must be >= 1".to_string());
                }
            }
            "--rollout-truncate" => {
                let v = next_val(&mut i, "--rollout-truncate")?;
                rollout_truncate = v
                    .parse()
                    .map_err(|_| format!("invalid --rollout-truncate '{v}'"))?;
            }
            "--rollout-vr-plies" => {
                let v = next_val(&mut i, "--rollout-vr-plies")?;
                rollout_vr_plies = v
                    .parse()
                    .map_err(|_| format!("invalid --rollout-vr-plies '{v}'"))?;
            }
            "--explore-prob" => {
                let v = next_val(&mut i, "--explore-prob")?;
                explore_prob = v
                    .parse()
                    .map_err(|_| format!("invalid --explore-prob '{v}'"))?;
                if !explore_prob.is_finite() || !(0.0..=1.0).contains(&explore_prob) {
                    return Err(format!("--explore-prob must be in [0, 1], got {v}"));
                }
            }
            "--trapped-contact" => trapped_contact = true,
            "--pre-bearoff" => pre_bearoff = true,
            "--extreme-contact" => {
                trapped_contact = true;
                extreme_contact = true;
            }
            "--include-siblings" => include_siblings = true,
            "--sibling-top-k" => {
                let v = next_val(&mut i, "--sibling-top-k")?;
                sibling_top_k = v
                    .parse()
                    .map_err(|_| format!("invalid --sibling-top-k '{v}'"))?;
                if sibling_top_k == 0 {
                    return Err("--sibling-top-k must be >= 1".to_string());
                }
            }
            "--threads" => {
                let v = next_val(&mut i, "--threads")?;
                threads = v.parse().map_err(|_| format!("invalid --threads '{v}'"))?;
                if threads == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
            }
            "--seed" => {
                let v = next_val(&mut i, "--seed")?;
                seed = v.parse().map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            "--out" => out = Some(PathBuf::from(next_val(&mut i, "--out")?)),
            "--metrics-log" => {
                let v = next_val(&mut i, "--metrics-log")?;
                metrics_log = if v.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(v))
                };
            }
            "--resume" => resume = true,
            "--checkpoint-every" => {
                let v = next_val(&mut i, "--checkpoint-every")?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --checkpoint-every '{v}'"))?;
                checkpoint_every_override = Some(n);
            }
            other => return Err(format!("unknown argument: '{other}'")),
        }
        i += 1;
    }

    let model = model.ok_or_else(|| "--model PATH is required".to_string())?;
    let mode = mode.ok_or_else(|| "--mode {cubeful,prob5} is required".to_string())?;
    let out = out.ok_or_else(|| "--out PATH is required".to_string())?;
    if pre_bearoff {
        if trapped_contact
            || include_siblings
            || broad_positions != 0
            || mode != BankMode::Prob5
            || hard_positions == 0
        {
            return Err(
                "--pre-bearoff requires Prob5 hard positions only, without other mining flags"
                    .into(),
            );
        }
        trapped_contact = true;
    }
    if trapped_contact && (mode != BankMode::Prob5 || hard_positions == 0) {
        return Err("--trapped-contact requires --mode prob5 and positive --hard-positions".into());
    }
    if broad_positions == 0 && hard_positions == 0 {
        return Err(
            "at least one of --broad-positions or --hard-positions must be > 0".to_string(),
        );
    }

    let checkpoint_every_broad =
        checkpoint_every_override.unwrap_or(DEFAULT_CHECKPOINT_EVERY_BROAD);
    let checkpoint_every_hard = checkpoint_every_override.unwrap_or(DEFAULT_CHECKPOINT_EVERY_HARD);

    Ok(CliArgs {
        model,
        bearoff,
        bearoff_explicit,
        mode,
        broad_positions,
        hard_positions,
        hard_weight,
        rollout_trials,
        rollout_truncate,
        rollout_vr_plies,
        explore_prob,
        trapped_contact,
        extreme_contact,
        pre_bearoff,
        include_siblings,
        sibling_top_k,
        threads,
        seed,
        out,
        metrics_log,
        resume,
        checkpoint_every_broad,
        checkpoint_every_hard,
        raw_argv,
    })
}

// ============================================================================
// Deterministic RNG (SplitMix64)
// ============================================================================

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        Self::mix(self.0)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn bounded(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        let b = bound as u64;
        let limit = u64::MAX - (u64::MAX % b);
        loop {
            let x = self.next_u64();
            if x < limit {
                return (x % b) as usize;
            }
        }
    }

    #[inline]
    fn roll_dice(&mut self) -> (i32, i32) {
        let d1 = (self.bounded(6) + 1) as i32;
        let d2 = (self.bounded(6) + 1) as i32;
        (d1, d2)
    }
}

// ============================================================================
// Structured JSONL Telemetry Logger (aligned with tools/metrics_log.py)
// ============================================================================

fn utc_iso8601_now() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil-from-days algorithm (UTC).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if month <= 2 { 1 } else { 0 };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

struct MetricsLogger {
    run_id: String,
    file: Option<Mutex<File>>,
}

impl MetricsLogger {
    fn new(path: Option<&Path>) -> Result<Self, String> {
        let unix_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let run_id = env::var("BG_RUN_ID")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("label_bank_{unix_s}"));

        let file = match path {
            Some(p) => {
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).map_err(|e| {
                            format!("create metrics dir '{}': {e}", parent.display())
                        })?;
                    }
                }
                let f = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                    .map_err(|e| format!("open metrics log '{}': {e}", p.display()))?;
                Some(Mutex::new(f))
            }
            None => None,
        };
        Ok(Self { run_id, file })
    }

    fn emit(&self, event: &str, mut fields: Value) {
        let Some(ref mtx) = self.file else {
            return;
        };
        if let Some(obj) = fields.as_object_mut() {
            obj.insert("ts".to_string(), Value::String(utc_iso8601_now()));
            obj.insert("run_id".to_string(), Value::String(self.run_id.clone()));
            obj.insert("tool".to_string(), Value::String("label_bank".to_string()));
            obj.insert("event".to_string(), Value::String(event.to_string()));
        }
        let Ok(line) = serde_json::to_string(&fields) else {
            return;
        };
        if let Ok(mut f) = mtx.lock() {
            let _ = writeln!(f, "{line}");
            let _ = f.flush();
        }
    }
}

// ============================================================================
// Position Mining (Self-Play + Hard Contact / Backgame / Borderline Cube)
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum LabelKind {
    BroadChecker,
    BroadCube,
    HardContact,
    HardCube,
    RivalCandidate,
    SiblingAnchor,
}

impl LabelKind {
    #[inline]
    fn tag(self) -> u8 {
        match self {
            Self::BroadChecker => TAG_BROAD_CHECKER,
            Self::BroadCube => TAG_BROAD_CUBE,
            Self::HardContact => TAG_HARD_CONTACT,
            Self::HardCube => TAG_HARD_CUBE,
            Self::RivalCandidate => TAG_RIVAL_CANDIDATE,
            Self::SiblingAnchor => TAG_SIBLING_ANCHOR,
        }
    }

    #[inline]
    fn is_rollout(self) -> bool {
        matches!(
            self,
            Self::HardContact | Self::HardCube | Self::RivalCandidate
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct MinedItem {
    board: BoardState,
    cube: Option<CubeState>,
    kind: LabelKind,
    /// For `cubeful` rows, whether input col 199 (`is_cube_action`) is 1.0.
    is_cube_action: bool,
    /// Sample weight for broad / sibling-anchor rows (1.0 by default).
    weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DedupKey {
    packed: [u8; 29],
    persp: u8,
    is_cube_action: bool,
}

fn make_dedup_key(board: &BoardState, cube: Option<CubeState>, is_cube_action: bool) -> DedupKey {
    let persp = cube.map_or(0u8, |c| c.persp_for(board.turn) as u8);
    DedupKey {
        packed: CacheKey::pack_board(board),
        persp,
        is_cube_action,
    }
}

/// Returns `(has_contact, is_backgame, is_hard_contact)` for a non-terminal board.
///
/// PureTD board convention:
/// - `points[0..24]`: `> 0` WHITE moving `23 -> 0` (home `0..6`, opp home `18..24`)
/// - `< 0` BLACK moving `0 -> 23` (home `18..24`, opp home `0..6`)
fn classify_board_difficulty(board: &BoardState) -> (bool, bool, bool) {
    let mut white_back: i32 = -1;
    let mut black_back: i32 = 24;
    let mut white_opp_home_anchors = 0u32;
    let mut black_opp_home_anchors = 0u32;
    let mut white_opp_home_checkers = 0i32;
    let mut black_opp_home_checkers = 0i32;
    let mut blots = 0u32;

    for (idx, &c) in board.points.iter().enumerate() {
        let p = idx as i32;
        if c > 0 {
            if p > white_back {
                white_back = p;
            }
            if c == 1 {
                blots += 1;
            }
            if idx >= 18 {
                white_opp_home_checkers += c;
                if c >= 2 {
                    white_opp_home_anchors += 1;
                }
            }
        } else if c < 0 {
            if p < black_back {
                black_back = p;
            }
            if c == -1 {
                blots += 1;
            }
            if idx < 6 {
                black_opp_home_checkers += -c;
                if c <= -2 {
                    black_opp_home_anchors += 1;
                }
            }
        }
    }

    if board.bar[0] > 0 {
        white_back = 24;
    }
    if board.bar[1] > 0 {
        black_back = -1;
    }

    let has_contact = board.bar[0] > 0 || board.bar[1] > 0 || white_back > black_back;
    if !has_contact {
        return (false, false, false);
    }

    let is_backgame = white_opp_home_anchors >= 2
        || black_opp_home_anchors >= 2
        || white_opp_home_checkers >= 4
        || black_opp_home_checkers >= 4;
    let bar_active = board.bar[0] > 0 || board.bar[1] > 0;
    let is_hard = is_backgame || bar_active || blots >= 3;
    (true, is_backgame, is_hard)
}

/// At least four made points in a six-point window ahead of a trapped
/// opposing checker. A checker on the bar starts outside the board.
fn has_blockade(b: &BoardState) -> bool {
    b.points.windows(6).enumerate().any(|(i, window)| {
        (window.iter().filter(|&&p| p >= 2).count() >= 4
            && (b.bar[1] > 0 || b.points[..i].iter().any(|&p| p < 0)))
            || (window.iter().filter(|&&p| p <= -2).count() >= 4
                && (b.bar[0] > 0 || b.points[i + 6..].iter().any(|&p| p > 0)))
    })
}

#[inline]
fn encode_item_features(
    board: &BoardState,
    cube: Option<CubeState>,
    is_cube_action: bool,
    mode: BankMode,
) -> [f32; MAX_FEAT_DIM] {
    let mut out = [0.0f32; MAX_FEAT_DIM];
    let base: &mut [f32; NUM_FEATURES_196] = (&mut out[..NUM_FEATURES_196]).try_into().unwrap();
    encode_board_196(board, base);
    if mode == BankMode::Cubeful {
        let c = cube.expect("cubeful item must carry cube state");
        let persp = c.persp_for(board.turn) as usize;
        out[BASE_FEATURES_196 + persp] = 1.0;
        out[BASE_FEATURES_196 + 3] = if is_cube_action { 1.0 } else { 0.0 };
    }
    out
}

#[inline]
fn clamp_prob5_f64(raw: [f64; 5]) -> [f64; 5] {
    let p0 = raw[0].clamp(0.0, 1.0);
    let p1 = raw[1].clamp(0.0, 1.0).min(p0);
    let lose = (1.0 - p0).clamp(0.0, 1.0);
    let p3 = raw[3].clamp(0.0, 1.0).min(lose);
    let p2 = raw[2].clamp(0.0, 1.0).min(p1);
    let p4 = raw[4].clamp(0.0, 1.0).min(p3);
    [p0, p1, p2, p3, p4]
}

struct MinedBank {
    broad: Vec<MinedItem>,
    hard: Vec<MinedItem>,
    rivals: Vec<MinedItem>,
    games_played: usize,
    interrupted: bool,
}

#[derive(Clone, Copy)]
struct MineBatchNeed {
    need_broad_checker: bool,
    need_broad_cube: bool,
    need_hard_contact: bool,
    need_hard_cube: bool,
    relaxed: bool,
    open_strata: Option<[bool; 4]>,
}

type MinedHardEntry = (DedupKey, MinedItem, Vec<(DedupKey, MinedItem)>);

struct MinedGameResult {
    broad: Vec<(DedupKey, MinedItem)>,
    hard: Vec<MinedHardEntry>,
}

#[allow(clippy::too_many_arguments)]
fn mine_single_game(
    engine_0ply: &Engine,
    scratch: &mut SearchScratch,
    mode: BankMode,
    explore_prob: f64,
    trapped_contact: bool,
    include_siblings: bool,
    sibling_top_k: usize,
    seed: u64,
    game_idx: usize,
    need: MineBatchNeed,
) -> Result<MinedGameResult, String> {
    let game_seed = seed
        ^ 0x4D49_4E45_5F53_4545
        ^ ((game_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut rng = SplitMix64::new(game_seed);

    let mut board = BoardState::initial();
    let (mut d1, mut d2) = loop {
        let (a, b) = rng.roll_dice();
        if a != b {
            break (a, b);
        }
    };
    board.turn = if d1 > d2 { WHITE } else { 1 - WHITE };
    let mut cube = if mode == BankMode::Cubeful {
        Some(CubeState::centered(true))
    } else {
        None
    };

    let max_broad_per_game = 10usize;
    let max_hard_per_game = if trapped_contact { 1 } else { 4 };
    let mut broad_this_game = 0usize;
    let mut hard_this_game = 0usize;

    let mut broad: Vec<(DedupKey, MinedItem)> = Vec::with_capacity(max_broad_per_game);
    let mut hard: Vec<MinedHardEntry> = Vec::with_capacity(max_hard_per_game);
    let mut seen_game: Vec<DedupKey> =
        Vec::with_capacity(max_broad_per_game + max_hard_per_game * 3);

    for ply in 0..MAX_GAME_PLIES {
        if board.is_game_over() {
            break;
        }
        if ply > 0 {
            let (a, b) = rng.roll_dice();
            d1 = a;
            d2 = b;
        }

        // Pre-roll cube phase in cubeful mode (never on opening ply 0).
        if mode == BankMode::Cubeful && ply > 0 {
            let c = cube.expect("cubeful game has cube");
            if c.can_offer(board.turn) && c.value < 64 {
                if let Ok(ev) = engine_0ply.analyze_cube(&board, c, 0, scratch) {
                    let borderline = (ev.v_double_take - ev.v_no_double).abs()
                        < BORDERLINE_CUBE_MINE_MARGIN
                        || (ev.v_double_take - 1.0).abs() < BORDERLINE_CUBE_MINE_MARGIN;

                    if borderline && need.need_hard_cube && hard_this_game < max_hard_per_game {
                        let key = make_dedup_key(&board, Some(c), true);
                        if !seen_game.contains(&key) {
                            seen_game.push(key);
                            hard.push((
                                key,
                                MinedItem {
                                    board,
                                    cube: Some(c),
                                    kind: LabelKind::HardCube,
                                    is_cube_action: true,
                                    weight: 1.0,
                                },
                                Vec::new(),
                            ));
                            hard_this_game += 1;
                        }
                    } else if need.need_broad_cube
                        && broad_this_game < max_broad_per_game
                        && rng.next_f64() < 0.25
                    {
                        let key = make_dedup_key(&board, Some(c), true);
                        if !seen_game.contains(&key) {
                            seen_game.push(key);
                            broad.push((
                                key,
                                MinedItem {
                                    board,
                                    cube: Some(c),
                                    kind: LabelKind::BroadCube,
                                    is_cube_action: true,
                                    weight: 1.0,
                                },
                            ));
                            broad_this_game += 1;
                        }
                    }

                    if ev.should_double {
                        if !ev.should_take {
                            break; // Opponent drops -> game ends.
                        }
                        cube = Some(c.after_take(board.turn));
                    }
                }
            }
        }

        let moves = engine_0ply
            .analyze_moves(&board, (d1, d2), cube, 0, scratch)
            .map_err(|e| format!("self-play analyze_moves failed: {e}"))?;

        if moves.is_empty() {
            board.switch_turn();
            continue;
        }

        // Classify difficulty & collect checker-phase positions.
        let (has_contact, is_backgame, is_hard_board) = classify_board_difficulty(&board);
        let close_decision = moves.len() >= 2 && (moves[0].score - moves[1].score).abs() < 0.06;
        let is_hard_contact = if trapped_contact {
            ply >= 12
                && close_decision
                && has_blockade(&board)
                && need
                    .open_strata
                    .is_none_or(|open| extreme_stratum(&board).is_some_and(|i| open[i]))
        } else {
            has_contact
                && (is_backgame
                    || (is_hard_board && close_decision)
                    || (need.relaxed && close_decision))
        };

        if ply >= 2
            && is_hard_contact
            && need.need_hard_contact
            && hard_this_game < max_hard_per_game
        {
            let key = make_dedup_key(&board, cube, false);
            if !seen_game.contains(&key) {
                seen_game.push(key);
                let mut item_rivals: Vec<(DedupKey, MinedItem)> = Vec::with_capacity(2);
                // Include the best move in the targeted sample, so both sides
                // of a close decision receive the same rollout budget.
                let choices = if trapped_contact {
                    &moves[..2]
                } else {
                    &moves[1..]
                };
                for m in choices {
                    if item_rivals.len() >= 2 {
                        break;
                    }
                    let rstate = m.play.resulting_state;
                    if rstate.is_game_over() {
                        continue;
                    }
                    let r_is_cube_action = cube.is_some_and(|c| c.can_offer(rstate.turn));
                    let rkey = make_dedup_key(&rstate, cube, r_is_cube_action);
                    if !seen_game.contains(&rkey) {
                        seen_game.push(rkey);
                        item_rivals.push((
                            rkey,
                            MinedItem {
                                board: rstate,
                                cube,
                                kind: LabelKind::RivalCandidate,
                                is_cube_action: r_is_cube_action,
                                weight: 1.0,
                            },
                        ));
                    }
                }
                if !trapped_contact || item_rivals.len() == 2 {
                    hard.push((
                        key,
                        MinedItem {
                            board,
                            cube,
                            kind: LabelKind::HardContact,
                            is_cube_action: false,
                            weight: 1.0,
                        },
                        item_rivals,
                    ));
                    hard_this_game += 1;
                    if trapped_contact && !need.need_broad_checker {
                        break;
                    }
                }
            }
        } else if ply >= 1
            && need.need_broad_checker
            && broad_this_game < max_broad_per_game
            && rng.next_f64() < 0.25
        {
            if include_siblings {
                let non_term: Vec<BoardState> = moves
                    .iter()
                    .map(|m| m.play.resulting_state)
                    .filter(|s| !s.is_game_over())
                    .collect();
                if !non_term.is_empty() {
                    let n_total = non_term.len();
                    let n_top = sibling_top_k.min(n_total);
                    let n_rest = n_total - n_top;
                    let w_top = if n_rest > 0 {
                        0.70f32 / (n_top as f32)
                    } else {
                        1.0f32 / (n_top as f32)
                    };
                    let w_rest = if n_rest > 0 {
                        0.30f32 / (n_rest as f32)
                    } else {
                        0.0f32
                    };
                    let mut added_any = false;
                    for (idx, rstate) in non_term.into_iter().enumerate() {
                        let r_is_cube_action = cube.is_some_and(|c| c.can_offer(rstate.turn));
                        let rkey = make_dedup_key(&rstate, cube, r_is_cube_action);
                        if !seen_game.contains(&rkey) {
                            seen_game.push(rkey);
                            let (kind, weight) = if idx < n_top {
                                (LabelKind::BroadChecker, w_top)
                            } else {
                                (LabelKind::SiblingAnchor, w_rest)
                            };
                            broad.push((
                                rkey,
                                MinedItem {
                                    board: rstate,
                                    cube,
                                    kind,
                                    is_cube_action: r_is_cube_action,
                                    weight,
                                },
                            ));
                            added_any = true;
                        }
                    }
                    if added_any {
                        broad_this_game += 1;
                    }
                }
            } else {
                let key = make_dedup_key(&board, cube, false);
                if !seen_game.contains(&key) {
                    seen_game.push(key);
                    broad.push((
                        key,
                        MinedItem {
                            board,
                            cube,
                            kind: LabelKind::BroadChecker,
                            is_cube_action: false,
                            weight: 1.0,
                        },
                    ));
                    broad_this_game += 1;
                }
            }
        }

        // Mild root exploration: with probability `explore_prob`, sample uniformly among
        // top-3 legal moves within `0.10` equity of best.
        let chosen_idx = if explore_prob > 0.0 && moves.len() > 1 && rng.next_f64() < explore_prob {
            let best_score = moves[0].score;
            let mut elig = 1usize;
            for m in moves.iter().skip(1).take(2) {
                if best_score - m.score <= EXPLORE_EQUITY_WINDOW {
                    elig += 1;
                } else {
                    break;
                }
            }
            if elig > 1 {
                rng.bounded(elig)
            } else {
                0
            }
        } else {
            0
        };

        board = moves[chosen_idx].play.resulting_state;
    }

    Ok(MinedGameResult { broad, hard })
}

#[allow(clippy::too_many_arguments)]
fn mine_positions(
    pool: &rayon::ThreadPool,
    engine_0ply: &Engine,
    mode: BankMode,
    broad_target: usize,
    hard_target: usize,
    explore_prob: f64,
    trapped_contact: bool,
    include_siblings: bool,
    sibling_top_k: usize,
    seed: u64,
    extreme_contact: bool,
    t_run_start: Instant,
    logger: &MetricsLogger,
) -> Result<MinedBank, String> {
    let broad_cube_target = if mode == BankMode::Cubeful {
        (broad_target / 4).min(broad_target)
    } else {
        0
    };
    let broad_checker_target = broad_target - broad_cube_target;

    let hard_cube_target = if mode == BankMode::Cubeful {
        (hard_target / 3).min(hard_target)
    } else {
        0
    };
    let hard_contact_target = hard_target - hard_cube_target;

    let mut broad_checker_count = 0usize;
    let mut broad_cube_count = 0usize;
    let mut hard_contact_count = 0usize;
    let mut hard_cube_count = 0usize;

    let mut broad: Vec<MinedItem> = Vec::with_capacity(broad_target);
    let mut hard: Vec<MinedItem> = Vec::with_capacity(hard_target);
    let mut rivals: Vec<MinedItem> = Vec::with_capacity(hard_contact_target * 2);
    let mut seen: HashSet<DedupKey> =
        HashSet::with_capacity((broad_target + hard_target * 3).max(256));

    let mut remaining = extreme_contact.then(|| extreme_quotas(hard_target));
    let max_games = (broad_target + hard_target).max(64) * if extreme_contact { 500 } else { 50 };
    let relax_after_games = (broad_target + hard_target).max(32) * 15;
    // Fixed batch size independent of thread count so 1-thread and 14-thread runs
    // merge in identical ascending game_idx order and produce bit-identical banks.
    let batch_games = ((broad_target + hard_target) / 4).clamp(16, 256);
    let mine_target = broad_target + hard_target;

    let t_mine = Instant::now();
    let mut last_metrics_log = Instant::now();
    let mut last_stderr_log = Instant::now();
    let mut games_played = 0usize;
    let mut interrupted = stop_requested();

    let emit_mine_progress = |broad_n: usize,
                              hard_n: usize,
                              rivals_n: usize,
                              games_n: usize,
                              force: bool,
                              last_metrics: &mut Instant,
                              last_stderr: &mut Instant| {
        let do_metrics = force || last_metrics.elapsed().as_secs_f64() >= 1.5;
        let do_stderr = force || last_stderr.elapsed().as_secs_f64() >= 5.0;
        if !do_metrics && !do_stderr {
            return;
        }
        let mine_done = broad_n + hard_n;
        let mine_s = t_mine.elapsed().as_secs_f64();
        let elapsed_s = t_run_start.elapsed().as_secs_f64();
        let rate = if mine_s > 1e-6 && mine_done > 0 {
            (mine_done as f64) / mine_s
        } else {
            0.0
        };
        let rem = mine_target.saturating_sub(mine_done) as f64;
        let eta_s = if rate > 1e-6 { rem / rate } else { 0.0 };

        if do_metrics {
            *last_metrics = Instant::now();
            logger.emit(
                "progress",
                json!({
                    "phase": "mine",
                    "items": mine_done,
                    "total_items": mine_target,
                    "items_per_sec": rate,
                    "elapsed_s": elapsed_s,
                    "eta_s": eta_s,
                    "games_played": games_n,
                    "mined_broad": broad_n,
                    "mined_hard": hard_n,
                    "mined_rivals": rivals_n,
                }),
            );
        }
        if do_stderr && mine_done > 0 && mine_done < mine_target {
            *last_stderr = Instant::now();
            eprintln!(
                "mining: broad={broad_n}/{broad_target} hard={hard_n}/{hard_target} rivals={rivals_n} games={games_n} ({rate:.0} pos/s, eta {eta_s:.1}s)"
            );
        }
    };

    emit_mine_progress(
        0,
        0,
        0,
        0,
        true,
        &mut last_metrics_log,
        &mut last_stderr_log,
    );

    // Allocate ONE persistent `SearchScratch` per mining worker across all batches.
    let n_mine_workers = pool.current_num_threads().max(1);
    let mut mine_scratches: Vec<SearchScratch> = (0..n_mine_workers)
        .map(|_| engine_0ply.new_scratch())
        .collect();

    while !interrupted
        && ((broad_checker_count + broad_cube_count) < broad_target || hard.len() < hard_target)
        && games_played < max_games
    {
        let batch_start = games_played;
        let batch_end = (batch_start + batch_games).min(max_games);
        let batch_len = batch_end - batch_start;
        let relaxed_batch = batch_start >= relax_after_games;
        let broad_2ply_done = broad_checker_count + broad_cube_count;
        let need = MineBatchNeed {
            need_broad_checker: broad_2ply_done < broad_target
                && (broad_checker_count < broad_checker_target || relaxed_batch),
            need_broad_cube: mode == BankMode::Cubeful
                && broad_2ply_done < broad_target
                && (broad_cube_count < broad_cube_target || relaxed_batch),
            need_hard_contact: hard.len() < hard_target
                && (hard_contact_count < hard_contact_target || relaxed_batch),
            need_hard_cube: mode == BankMode::Cubeful
                && hard.len() < hard_target
                && (hard_cube_count < hard_cube_target || relaxed_batch),
            relaxed: relaxed_batch,
            open_strata: remaining.map(|counts| counts.map(|n| n > 0)),
        };

        let next_off = AtomicUsize::new(0);
        let worker_batches: Result<Vec<Vec<(usize, MinedGameResult)>>, String> =
            pool.install(|| {
                mine_scratches
                    .par_iter_mut()
                    .map(|scratch| {
                        let mut local = Vec::with_capacity((batch_len / n_mine_workers) + 4);
                        loop {
                            let off = next_off.fetch_add(1, Ordering::Relaxed);
                            if off >= batch_len {
                                break;
                            }
                            let game_idx = batch_start + off;
                            let res = mine_single_game(
                                engine_0ply,
                                scratch,
                                mode,
                                explore_prob,
                                trapped_contact,
                                include_siblings,
                                sibling_top_k,
                                seed,
                                game_idx,
                                need,
                            )?;
                            local.push((off, res));
                        }
                        Ok(local)
                    })
                    .collect()
            });
        let mut ordered: Vec<Option<MinedGameResult>> = (0..batch_len).map(|_| None).collect();
        for local in worker_batches? {
            for (off, res) in local {
                ordered[off] = Some(res);
            }
        }
        let batch_results: Vec<MinedGameResult> = ordered
            .into_iter()
            .map(|o| o.expect("mined game slot"))
            .collect();

        for game_res in batch_results {
            games_played += 1;
            let relaxed = games_played > relax_after_games;

            let mut accept_trailing_siblings = false;
            for (key, item) in game_res.broad {
                let broad_2ply_done = broad_checker_count + broad_cube_count;
                if matches!(item.kind, LabelKind::SiblingAnchor) {
                    if accept_trailing_siblings && seen.insert(key) {
                        broad.push(item);
                    }
                    continue;
                }
                if broad_2ply_done >= broad_target {
                    accept_trailing_siblings = false;
                    continue;
                }
                let ok_quota = match item.kind {
                    LabelKind::BroadChecker => {
                        broad_checker_count < broad_checker_target || relaxed
                    }
                    LabelKind::BroadCube => broad_cube_count < broad_cube_target || relaxed,
                    _ => false,
                };
                if ok_quota && seen.insert(key) {
                    match item.kind {
                        LabelKind::BroadChecker => {
                            broad_checker_count += 1;
                            accept_trailing_siblings = include_siblings;
                        }
                        LabelKind::BroadCube => {
                            broad_cube_count += 1;
                            accept_trailing_siblings = false;
                        }
                        _ => {}
                    }
                    broad.push(item);
                } else if matches!(item.kind, LabelKind::BroadCube) {
                    accept_trailing_siblings = false;
                }
            }

            for (key, item, item_rivals) in game_res.hard {
                if hard.len() >= hard_target {
                    break;
                }
                let ok_quota = match item.kind {
                    LabelKind::HardContact => hard_contact_count < hard_contact_target || relaxed,
                    LabelKind::HardCube => hard_cube_count < hard_cube_target || relaxed,
                    _ => false,
                };
                if trapped_contact && item_rivals.iter().any(|(key, _)| seen.contains(key)) {
                    continue;
                }
                // Workers see a snapshot at batch start. Allocate the last
                // slots only here, in game order, after deduplication.
                if let Some(counts) = &mut remaining {
                    let i = extreme_stratum(&item.board).ok_or("unexpected non-extreme root")?;
                    if !ok_quota || seen.contains(&key) || counts[i] == 0 {
                        continue;
                    }
                    counts[i] -= 1;
                }
                if ok_quota && seen.insert(key) {
                    match item.kind {
                        LabelKind::HardContact => hard_contact_count += 1,
                        LabelKind::HardCube => hard_cube_count += 1,
                        _ => {}
                    }
                    hard.push(item);
                    for (rkey, ritem) in item_rivals {
                        if seen.insert(rkey) {
                            rivals.push(ritem);
                        }
                    }
                }
            }

            if (broad_checker_count + broad_cube_count) >= broad_target && hard.len() >= hard_target
            {
                break;
            }
        }

        emit_mine_progress(
            broad_checker_count + broad_cube_count,
            hard.len(),
            rivals.len(),
            games_played,
            false,
            &mut last_metrics_log,
            &mut last_stderr_log,
        );

        if stop_requested() {
            interrupted = true;
            break;
        }
    }

    emit_mine_progress(
        broad_checker_count + broad_cube_count,
        hard.len(),
        rivals.len(),
        games_played,
        true,
        &mut last_metrics_log,
        &mut last_stderr_log,
    );

    if let Some(counts) = remaining.filter(|c| !interrupted && *c != [0; 4]) {
        return Err(format!(
            "insufficient extreme contacts after {games_played} games, missing {counts:?}"
        ));
    }
    Ok(MinedBank {
        broad,
        hard,
        rivals,
        games_played,
        interrupted,
    })
}

// ============================================================================
// Labeling (Broad 2-Ply / 3-Ply-Cube + Hard/Rival Truncated VR Rollouts)
// ============================================================================

/// Compact inline labeled row (zero inner heap allocation; `x_slice(dim)` borrows directly).
#[derive(Clone)]
struct LabeledRow {
    x: [f32; MAX_FEAT_DIM],
    tgt_scalar: f32,
    tgt_prob5: [f32; 5],
    w: f32,
    tag: u8,
    upgraded_3ply_cube: bool,
}

impl LabeledRow {
    #[inline]
    fn x_slice(&self, feat_dim: usize) -> &[f32] {
        &self.x[..feat_dim]
    }
}

fn label_broad_item(
    engine: &Engine,
    mode: BankMode,
    item: &MinedItem,
    scratch: &mut SearchScratch,
) -> Result<LabeledRow, String> {
    scratch.clear_local_cache();
    let x = encode_item_features(&item.board, item.cube, item.is_cube_action, mode);
    match (mode, item.kind) {
        (BankMode::Cubeful, LabelKind::BroadChecker) if !item.is_cube_action => {
            let c = item.cube.expect("cubeful broad checker needs cube");
            let raw = engine
                .eval_post_cube(&item.board, Some(c), 2, scratch)
                .map_err(|e| format!("broad 2-ply eval_post_cube failed: {e}"))?;
            let val = clamp_cubeful_leaf_board(raw, &item.board, c.gammons_count());
            Ok(LabeledRow {
                x,
                tgt_scalar: val as f32,
                tgt_prob5: [0.0; 5],
                w: item.weight,
                tag: item.kind.tag(),
                upgraded_3ply_cube: false,
            })
        }
        (BankMode::Cubeful, LabelKind::BroadCube | LabelKind::BroadChecker) => {
            let c = item.cube.expect("cubeful broad cube needs cube");
            let ev2 = engine
                .analyze_cube(&item.board, c, 2, scratch)
                .map_err(|e| format!("broad 2-ply analyze_cube failed: {e}"))?;
            let borderline = (ev2.v_double_take - ev2.v_no_double).abs()
                < BORDERLINE_CUBE_2PLY_MARGIN
                || (ev2.v_double_take - 1.0).abs() < BORDERLINE_CUBE_2PLY_MARGIN;
            let (ev, upgraded) = if borderline {
                let ev3 = engine
                    .analyze_cube_preset(&item.board, c, AnalysisPreset::Analysis3PlyCube, scratch)
                    .map_err(|e| format!("broad 3-ply analyze_cube_preset failed: {e}"))?;
                (ev3, true)
            } else {
                (ev2, false)
            };
            let persp = c.persp_for(item.board.turn);
            let folded = fold_money_cube(ev.v_no_double, ev.v_double_take, persp, c.jacoby, true);
            let val = clamp_cubeful_leaf_board(folded, &item.board, c.gammons_count());
            Ok(LabeledRow {
                x,
                tgt_scalar: val as f32,
                tgt_prob5: [0.0; 5],
                w: item.weight,
                tag: item.kind.tag(),
                upgraded_3ply_cube: upgraded,
            })
        }
        (BankMode::Cubeful, LabelKind::SiblingAnchor) => {
            let c = item.cube.expect("cubeful sibling anchor needs cube");
            let val = engine
                .value(&item.board, Some(c), item.is_cube_action, scratch)
                .map_err(|e| format!("sibling 0-ply value failed: {e}"))?;
            Ok(LabeledRow {
                x,
                tgt_scalar: val as f32,
                tgt_prob5: [0.0; 5],
                w: item.weight,
                tag: item.kind.tag(),
                upgraded_3ply_cube: false,
            })
        }
        (BankMode::Prob5, LabelKind::BroadChecker) => {
            let p = engine
                .value_2ply_prob5(&item.board, scratch)
                .map_err(|e| format!("broad value_2ply_prob5 failed: {e}"))?;
            let c = clamp_prob5_f64(p);
            Ok(LabeledRow {
                x,
                tgt_scalar: 0.0,
                tgt_prob5: [
                    c[0] as f32,
                    c[1] as f32,
                    c[2] as f32,
                    c[3] as f32,
                    c[4] as f32,
                ],
                w: item.weight,
                tag: item.kind.tag(),
                upgraded_3ply_cube: false,
            })
        }
        (BankMode::Prob5, LabelKind::SiblingAnchor) => {
            let (p32, _) = engine
                .value_prob5(&item.board, scratch)
                .map_err(|e| format!("sibling 0-ply value_prob5 failed: {e}"))?;
            let c = clamp_prob5_f64([
                p32[0] as f64,
                p32[1] as f64,
                p32[2] as f64,
                p32[3] as f64,
                p32[4] as f64,
            ]);
            Ok(LabeledRow {
                x,
                tgt_scalar: 0.0,
                tgt_prob5: [
                    c[0] as f32,
                    c[1] as f32,
                    c[2] as f32,
                    c[3] as f32,
                    c[4] as f32,
                ],
                w: item.weight,
                tag: item.kind.tag(),
                upgraded_3ply_cube: false,
            })
        }
        other => Err(format!("unexpected broad item kind {other:?}")),
    }
}

fn finalize_rollout_row(
    mode: BankMode,
    item: &MinedItem,
    hard_weight: f32,
    stats: &[puretd_search::CandidateRolloutStats],
) -> Result<LabeledRow, String> {
    let x = encode_item_features(&item.board, item.cube, item.is_cube_action, mode);
    match (mode, item.kind) {
        (BankMode::Cubeful, LabelKind::HardCube) => {
            let c = item.cube.expect("hard cube needs cube");
            let persp = c.persp_for(item.board.turn);
            let nd_mean = stats[0].mean;
            let dt_mean = if stats.len() > 1 { stats[1].mean } else { 0.0 };
            let folded = if c.can_offer(item.board.turn) {
                fold_money_cube(nd_mean, dt_mean, persp, c.jacoby, true)
            } else {
                nd_mean
            };
            let val = clamp_cubeful_leaf_board(folded, &item.board, c.gammons_count());
            Ok(LabeledRow {
                x,
                tgt_scalar: val as f32,
                tgt_prob5: [0.0; 5],
                w: hard_weight,
                tag: item.kind.tag(),
                upgraded_3ply_cube: false,
            })
        }
        (BankMode::Cubeful, LabelKind::HardContact | LabelKind::RivalCandidate) => {
            let c = item.cube.expect("cubeful rollout position needs cube");
            let val = clamp_cubeful_leaf_board(stats[0].mean, &item.board, c.gammons_count());
            Ok(LabeledRow {
                x,
                tgt_scalar: val as f32,
                tgt_prob5: [0.0; 5],
                w: hard_weight,
                tag: item.kind.tag(),
                upgraded_3ply_cube: false,
            })
        }
        (BankMode::Prob5, LabelKind::HardContact | LabelKind::RivalCandidate) => {
            let c = clamp_prob5_f64(stats[0].probs5_mean);
            Ok(LabeledRow {
                x,
                tgt_scalar: 0.0,
                tgt_prob5: [
                    c[0] as f32,
                    c[1] as f32,
                    c[2] as f32,
                    c[3] as f32,
                    c[4] as f32,
                ],
                w: hard_weight,
                tag: item.kind.tag(),
                upgraded_3ply_cube: false,
            })
        }
        other => Err(format!("unexpected rollout item kind {other:?}")),
    }
}

fn label_rollout_item(
    engine: &Engine,
    mode: BankMode,
    item: &MinedItem,
    base_ro_cfg: &RolloutConfig,
    hard_weight: f32,
    item_seed: u64,
    cancel: &CancelToken,
) -> Result<LabeledRow, String> {
    let mut ro_cfg = *base_ro_cfg;
    ro_cfg.seed = item_seed;

    match (mode, item.kind) {
        (BankMode::Cubeful, LabelKind::HardCube) => {
            let c = item.cube.expect("hard cube needs cube");
            let res = engine
                .rollout_cube(&item.board, c, &ro_cfg, cancel, |_| {})
                .map_err(|e| format!("rollout_cube failed: {e}"))?;
            let stats = [res.no_double, res.double_take];
            finalize_rollout_row(mode, item, hard_weight, &stats)
        }
        (BankMode::Cubeful, LabelKind::HardContact | LabelKind::RivalCandidate) => {
            let c = item.cube.expect("cubeful rollout position needs cube");
            let (_, _, stats) = engine
                .rollout_position(
                    &item.board,
                    Some(c),
                    item.is_cube_action,
                    &ro_cfg,
                    cancel,
                    |_, _| {},
                )
                .map_err(|e| format!("cubeful rollout_position failed: {e}"))?;
            finalize_rollout_row(mode, item, hard_weight, &[stats])
        }
        (BankMode::Prob5, LabelKind::HardContact | LabelKind::RivalCandidate) => {
            let (_, _, stats) = engine
                .rollout_position(&item.board, None, false, &ro_cfg, cancel, |_, _| {})
                .map_err(|e| format!("prob5 rollout_position failed: {e}"))?;
            finalize_rollout_row(mode, item, hard_weight, &[stats])
        }
        other => Err(format!("unexpected rollout item kind {other:?}")),
    }
}

/// Label a tail set of hard/rival items (`~2 * threads`) by splitting every item into
/// fine-grained trial-chunk tasks across `pool`, then reducing each item's outcomes in
/// strict ascending `trial_idx` order into `RolloutAccumulator` (0-ULP bit-identical to
/// single-threaded `label_rollout_item`, eliminating E-core tail stalls).
#[allow(clippy::too_many_arguments)]
fn label_rollout_tail_trial_split(
    pool: &rayon::ThreadPool,
    engine: &Engine,
    mode: BankMode,
    rollout_items: &[MinedItem],
    tail_abs_indices: &[usize],
    base_ro_cfg: &RolloutConfig,
    hard_weight: f32,
    seed: u64,
    cancel: &CancelToken,
    n_workers: usize,
) -> Result<Vec<(usize, LabeledRow)>, String> {
    struct TailOutcomeSlots {
        buf: Vec<UnsafeCell<TrialOutcome>>,
    }
    // SAFETY: Each chunk `t0..t1` for a tail item is claimed exclusively via `AtomicUsize`
    // and written only to its disjoint index range; read only after `pool.install` joins.
    unsafe impl Sync for TailOutcomeSlots {}
    impl TailOutcomeSlots {
        fn new(len: usize) -> Self {
            let mut buf = Vec::with_capacity(len);
            buf.resize_with(len, || UnsafeCell::new(TrialOutcome::default()));
            Self { buf }
        }
        #[inline]
        unsafe fn write(&self, idx: usize, val: TrialOutcome) {
            *self.buf[idx].get() = val;
        }
        #[inline]
        unsafe fn read(&self, idx: usize) -> TrialOutcome {
            *self.buf[idx].get()
        }
    }

    if tail_abs_indices.is_empty() {
        return Ok(Vec::new());
    }

    let n_tail = tail_abs_indices.len();
    let total_trials = base_ro_cfg.trials;
    let total_trials_usize = total_trials as usize;

    // 1. Prepare opening caches for all tail items in parallel across `pool`.
    let plans_res: Result<Vec<MoneyRolloutPlan>, String> = pool.install(|| {
        tail_abs_indices
            .par_iter()
            .map(|&abs_idx| {
                let item = &rollout_items[abs_idx];
                let mut ro_cfg = *base_ro_cfg;
                ro_cfg.threads = 1;
                ro_cfg.seed = seed ^ SplitMix64::mix(abs_idx as u64 + 1);
                match (mode, item.kind) {
                    (BankMode::Cubeful, LabelKind::HardCube) => {
                        let c = item.cube.expect("hard cube needs cube");
                        engine
                            .prepare_money_cube_rollout(&item.board, c, &ro_cfg, cancel)
                            .map_err(|e| format!("prepare tail cube rollout failed: {e}"))
                    }
                    (BankMode::Cubeful, LabelKind::HardContact | LabelKind::RivalCandidate) => {
                        let c = item.cube.expect("cubeful rollout needs cube");
                        engine
                            .prepare_money_position_rollout(
                                &item.board,
                                Some(c),
                                item.is_cube_action,
                                &ro_cfg,
                                cancel,
                            )
                            .map_err(|e| format!("prepare tail position rollout failed: {e}"))
                    }
                    (BankMode::Prob5, LabelKind::HardContact | LabelKind::RivalCandidate) => engine
                        .prepare_money_position_rollout(&item.board, None, false, &ro_cfg, cancel)
                        .map_err(|e| format!("prepare tail prob5 rollout failed: {e}")),
                    other => Err(format!("unexpected tail rollout item kind {other:?}")),
                }
            })
            .collect()
    });
    let plans = plans_res?;

    // 2. Flatten trial-chunk worklist across all tail items (4 trials/chunk for 1-branch,
    //    2 trials/chunk for 2-branch cube rollouts -> micro-batched AND fine-grained).
    let mut item_offsets: Vec<usize> = Vec::with_capacity(n_tail);
    let mut total_slots = 0usize;
    let mut tasks: Vec<(usize, u32, u32)> = Vec::new();
    for (ti, plan) in plans.iter().enumerate() {
        item_offsets.push(total_slots);
        let nb = plan.num_branches();
        total_slots += total_trials_usize * nb;
        let step = if nb >= 2 {
            (TAIL_TRIAL_CHUNK / 2).max(1)
        } else {
            TAIL_TRIAL_CHUNK
        };
        let mut t0 = 0u32;
        while t0 < total_trials {
            let t1 = (t0 + step).min(total_trials);
            tasks.push((ti, t0, t1));
            t0 = t1;
        }
    }

    let slots = TailOutcomeSlots::new(total_slots);
    let next_task = AtomicUsize::new(0);
    let workers = n_workers.min(tasks.len()).max(1);

    // 3. Execute all trial chunks dynamically across all cores without inter-item barriers.
    let exec_res: Result<(), String> = pool.install(|| {
        (0..workers)
            .into_par_iter()
            .try_for_each(|_| -> Result<(), String> {
                let mut ro_scratch = engine.checkout_rollout_scratch(false);
                let mut local_out: Vec<TrialOutcome> = Vec::with_capacity(8);
                loop {
                    if stop_requested() || cancel.is_cancelled() {
                        break;
                    }
                    let idx = next_task.fetch_add(1, Ordering::Relaxed);
                    if idx >= tasks.len() {
                        break;
                    }
                    let (ti, t0, t1) = tasks[idx];
                    let plan = &plans[ti];
                    let nb = plan.num_branches();
                    let n_out = (t1 - t0) as usize * nb;
                    local_out.resize(n_out, TrialOutcome::default());
                    plan.eval_trial_range(engine, t0, t1, cancel, &mut ro_scratch, &mut local_out)
                        .map_err(|e| format!("tail trial chunk failed: {e}"))?;
                    let base = item_offsets[ti] + (t0 as usize) * nb;
                    for (k, &val) in local_out[..n_out].iter().enumerate() {
                        // SAFETY: `(ti, t0..t1)` is exclusively owned by this task.
                        unsafe {
                            slots.write(base + k, val);
                        }
                    }
                }
                Ok(())
            })
    });
    exec_res?;

    if stop_requested() || cancel.is_cancelled() {
        return Ok(Vec::new());
    }

    // 4. Reduce each tail item in strict ascending `trial_idx` order (0-ULP bit-exact!).
    let mut rows = Vec::with_capacity(n_tail);
    for (ti, &abs_idx) in tail_abs_indices.iter().enumerate() {
        let nb = plans[ti].num_branches();
        let mut acc = RolloutAccumulator::new(nb);
        let mut trial_buf = vec![TrialOutcome::default(); nb];
        let item_base = item_offsets[ti];
        for t in 0..total_trials_usize {
            let off = item_base + t * nb;
            for (c, dst) in trial_buf.iter_mut().enumerate().take(nb) {
                // SAFETY: all tasks completed before `pool.install` returned.
                *dst = unsafe { slots.read(off + c) };
            }
            acc.push_trial(&trial_buf);
        }
        let snap = acc.snapshot();
        let row = finalize_rollout_row(mode, &rollout_items[abs_idx], hard_weight, &snap)?;
        rows.push((abs_idx, row));
    }
    Ok(rows)
}

// ============================================================================
// Pure-Rust Uncompressed .npz Writer & Reader (ZIP STORE + NumPy NPY v1.0)
// ============================================================================

const CRC32_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut k = 0usize;
        while k < 256 {
            let prev = tables[t - 1][k];
            tables[t][k] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            k += 1;
        }
        t += 1;
    }
    tables
};

#[inline]
fn crc32_update_slice_by_8(mut crc: u32, data: &[u8]) -> u32 {
    let (chunks, remainder) = data.as_chunks::<8>();
    for chunk in chunks {
        let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
        let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][(lo >> 24) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][(hi >> 24) as usize];
    }
    for &b in remainder {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = CRC32_TABLES[0][idx] ^ (crc >> 8);
    }
    crc
}

#[cfg(test)]
#[inline]
fn crc32_slice_by_8(data: &[u8]) -> u32 {
    !crc32_update_slice_by_8(0xFFFF_FFFFu32, data)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32_update_aarch64_hw(mut crc: u32, data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32b, __crc32d, __crc32h, __crc32w};

    let mut ptr = data.as_ptr();
    let mut rem = data.len();

    while rem >= 8 {
        let v = std::ptr::read_unaligned(ptr as *const u64).to_le();
        crc = __crc32d(crc, v);
        ptr = ptr.add(8);
        rem -= 8;
    }
    if rem >= 4 {
        let v = std::ptr::read_unaligned(ptr as *const u32).to_le();
        crc = __crc32w(crc, v);
        ptr = ptr.add(4);
        rem -= 4;
    }
    if rem >= 2 {
        let v = std::ptr::read_unaligned(ptr as *const u16).to_le();
        crc = __crc32h(crc, v);
        ptr = ptr.add(2);
        rem -= 2;
    }
    if rem == 1 {
        crc = __crc32b(crc, *ptr);
    }
    crc
}

#[inline]
fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: Runtime feature check confirmed ARMv8 CRC32 support.
            return unsafe { crc32_update_aarch64_hw(crc, data) };
        }
    }
    crc32_update_slice_by_8(crc, data)
}

#[inline]
fn crc32(data: &[u8]) -> u32 {
    !crc32_update(0xFFFF_FFFFu32, data)
}

#[cfg(target_endian = "little")]
#[inline]
fn f32_slice_as_le_bytes(data: &[f32]) -> &[u8] {
    // SAFETY: `f32` bytes are always initialized and valid `u8`, and on little-endian
    // platforms native `f32` matches NumPy `<f4` wire format bit-for-bit.
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) }
}

fn build_npy_header(descr: &str, shape: &[usize]) -> Vec<u8> {
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => {
            let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            format!("({})", parts.join(", "))
        }
    };
    let mut header =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}")
            .into_bytes();
    // NPY v1.0 preamble is 10 bytes (6 magic + 2 version + 2 u16 header_len).
    // Pad header with spaces + trailing '\n' so total header size is 64-byte aligned.
    let unpadded = 10 + header.len() + 1;
    let rem = unpadded % 64;
    if rem != 0 {
        header.resize(header.len() + (64 - rem), b' ');
    }
    header.push(b'\n');

    let mut out = Vec::with_capacity(10 + header.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    let hlen = u16::try_from(header.len()).expect("NPY v1.0 header exceeds u16::MAX");
    out.extend_from_slice(&hlen.to_le_bytes());
    out.extend_from_slice(&header);
    out
}

#[cfg(test)]
fn make_npy_f32(shape: &[usize], data: &[f32]) -> Vec<u8> {
    let expected: usize = shape.iter().product();
    assert_eq!(data.len(), expected);
    let mut buf = build_npy_header("<f4", shape);
    let byte_len = std::mem::size_of_val(data);
    buf.reserve(byte_len);
    #[cfg(target_endian = "little")]
    {
        buf.extend_from_slice(f32_slice_as_le_bytes(data));
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    buf
}

fn make_npy_utf8_bytes(json_str: &str) -> Vec<u8> {
    let raw = json_str.as_bytes();
    let descr = format!("|S{}", raw.len().max(1));
    let mut buf = build_npy_header(&descr, &[]);
    if raw.is_empty() {
        buf.push(0);
    } else {
        buf.extend_from_slice(raw);
    }
    buf
}

struct ZipCdEntry {
    name: &'static str,
    crc: u32,
    size: u32,
    local_off: u32,
}

fn write_zip_local_header<W: Write>(
    w: &mut W,
    name: &'static str,
    crc: u32,
    size: u64,
    offset: &mut u64,
    cd_entries: &mut Vec<ZipCdEntry>,
) -> Result<(), String> {
    let size_u32 = u32::try_from(size)
        .map_err(|_| format!("entry '{name}' exceeds 4 GiB standard ZIP limit"))?;
    let local_off = u32::try_from(*offset)
        .map_err(|_| "archive offset exceeds 4 GiB standard ZIP limit".to_string())?;
    let name_bytes = name.as_bytes();
    let name_len =
        u16::try_from(name_bytes.len()).map_err(|_| format!("entry name '{name}' too long"))?;

    w.write_all(&0x0403_4B50u32.to_le_bytes())
        .and_then(|_| w.write_all(&20u16.to_le_bytes()))
        .and_then(|_| w.write_all(&0u16.to_le_bytes()))
        .and_then(|_| w.write_all(&0u16.to_le_bytes())) // method 0 = STORE
        .and_then(|_| w.write_all(&0u16.to_le_bytes()))
        .and_then(|_| w.write_all(&0u16.to_le_bytes()))
        .and_then(|_| w.write_all(&crc.to_le_bytes()))
        .and_then(|_| w.write_all(&size_u32.to_le_bytes()))
        .and_then(|_| w.write_all(&size_u32.to_le_bytes()))
        .and_then(|_| w.write_all(&name_len.to_le_bytes()))
        .and_then(|_| w.write_all(&0u16.to_le_bytes()))
        .and_then(|_| w.write_all(name_bytes))
        .map_err(|e| format!("write zip local header '{name}': {e}"))?;

    *offset += 30 + (name_bytes.len() as u64) + size;
    cd_entries.push(ZipCdEntry {
        name,
        crc,
        size: size_u32,
        local_off,
    });
    Ok(())
}

fn finish_zip_stream<W: Write>(
    w: &mut W,
    offset: u64,
    cd_entries: &[ZipCdEntry],
) -> Result<(), String> {
    let cd_offset = u32::try_from(offset)
        .map_err(|_| "central directory offset exceeds 4 GiB standard ZIP limit".to_string())?;
    let mut cd_size: u64 = 0;

    for e in cd_entries {
        let name_bytes = e.name.as_bytes();
        let name_len = name_bytes.len() as u16;
        w.write_all(&0x0201_4B50u32.to_le_bytes())
            .and_then(|_| w.write_all(&20u16.to_le_bytes()))
            .and_then(|_| w.write_all(&20u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&e.crc.to_le_bytes()))
            .and_then(|_| w.write_all(&e.size.to_le_bytes()))
            .and_then(|_| w.write_all(&e.size.to_le_bytes()))
            .and_then(|_| w.write_all(&name_len.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u32.to_le_bytes()))
            .and_then(|_| w.write_all(&e.local_off.to_le_bytes()))
            .and_then(|_| w.write_all(name_bytes))
            .map_err(|err| format!("write zip central dir '{}': {err}", e.name))?;
        cd_size += 46 + (name_bytes.len() as u64);
    }

    let cd_size_u32 = u32::try_from(cd_size)
        .map_err(|_| "central directory size exceeds 4 GiB standard ZIP limit".to_string())?;
    let n_entries =
        u16::try_from(cd_entries.len()).map_err(|_| "too many zip entries".to_string())?;

    w.write_all(&0x0605_4B50u32.to_le_bytes())
        .and_then(|_| w.write_all(&0u16.to_le_bytes()))
        .and_then(|_| w.write_all(&0u16.to_le_bytes()))
        .and_then(|_| w.write_all(&n_entries.to_le_bytes()))
        .and_then(|_| w.write_all(&n_entries.to_le_bytes()))
        .and_then(|_| w.write_all(&cd_size_u32.to_le_bytes()))
        .and_then(|_| w.write_all(&cd_offset.to_le_bytes()))
        .and_then(|_| w.write_all(&0u16.to_le_bytes()))
        .and_then(|_| w.flush())
        .map_err(|e| format!("write zip EOCD: {e}"))?;
    Ok(())
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let s = buf
        .get(off..off + 2)
        .ok_or_else(|| format!("unexpected EOF reading u16 at offset {off}"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let s = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("unexpected EOF reading u32 at offset {off}"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_uncompressed_npz(path: &Path) -> Result<HashMap<String, Vec<u8>>, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("read partial npz '{}': {e}", path.display()))?;
    if bytes.len() < 22 {
        return Err(format!(
            "'{}' is too short to be a valid ZIP/NPZ",
            path.display()
        ));
    }

    // Locate End of Central Directory (PK\x05\x06) scanning backwards.
    let search_start = bytes.len().saturating_sub(65_557);
    let mut eocd_off = None;
    for pos in (search_start..=bytes.len() - 22).rev() {
        if bytes[pos..pos + 4] == 0x0605_4B50u32.to_le_bytes() {
            eocd_off = Some(pos);
            break;
        }
    }
    let eocd = eocd_off.ok_or_else(|| format!("missing ZIP EOCD in '{}'", path.display()))?;
    let n_entries = read_u16_le(&bytes, eocd + 10)? as usize;
    let cd_size = read_u32_le(&bytes, eocd + 12)? as usize;
    let cd_off = read_u32_le(&bytes, eocd + 16)? as usize;
    if cd_off
        .checked_add(cd_size)
        .is_none_or(|end| end > bytes.len())
    {
        return Err(format!(
            "invalid central directory bounds in '{}'",
            path.display()
        ));
    }

    let mut out = HashMap::with_capacity(n_entries);
    let mut pos = cd_off;
    for _ in 0..n_entries {
        if read_u32_le(&bytes, pos)? != 0x0201_4B50 {
            return Err(format!("corrupt central directory header at {pos}"));
        }
        let method = read_u16_le(&bytes, pos + 10)?;
        if method != 0 {
            return Err(format!(
                "unsupported ZIP compression method {method} (expected STORE=0)"
            ));
        }
        let expected_crc = read_u32_le(&bytes, pos + 16)?;
        let size = read_u32_le(&bytes, pos + 20)? as usize;
        let name_len = read_u16_le(&bytes, pos + 28)? as usize;
        let extra_len = read_u16_le(&bytes, pos + 30)? as usize;
        let comment_len = read_u16_le(&bytes, pos + 32)? as usize;
        let local_off = read_u32_le(&bytes, pos + 42)? as usize;

        let name_bytes = bytes
            .get(pos + 46..pos + 46 + name_len)
            .ok_or_else(|| "truncated entry name in central directory".to_string())?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| "non-UTF-8 entry name in NPZ".to_string())?
            .to_string();

        if read_u32_le(&bytes, local_off)? != 0x0403_4B50 {
            return Err(format!("corrupt local header for '{name}'"));
        }
        let l_name_len = read_u16_le(&bytes, local_off + 26)? as usize;
        let l_extra_len = read_u16_le(&bytes, local_off + 28)? as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        let data_end = data_start
            .checked_add(size)
            .ok_or_else(|| format!("entry '{name}' size overflow"))?;
        let payload = bytes
            .get(data_start..data_end)
            .ok_or_else(|| format!("truncated entry payload for '{name}'"))?;
        let actual_crc = crc32(payload);
        if actual_crc != expected_crc {
            return Err(format!(
                "CRC32 mismatch for '{name}' (expected {expected_crc:#010x}, got {actual_crc:#010x})"
            ));
        }
        out.insert(name, payload.to_vec());
        pos += 46 + name_len + extra_len + comment_len;
    }

    Ok(out)
}

fn parse_npy(raw: &[u8]) -> Result<(String, Vec<usize>, &[u8]), String> {
    if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" {
        return Err("invalid NPY magic".to_string());
    }
    let major = raw[6];
    let (header_start, header_len) = match major {
        1 => (10usize, u16::from_le_bytes([raw[8], raw[9]]) as usize),
        2 => {
            if raw.len() < 12 {
                return Err("truncated NPY v2 header".to_string());
            }
            (
                12usize,
                u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize,
            )
        }
        other => return Err(format!("unsupported NPY major version {other}")),
    };
    let data_start = header_start
        .checked_add(header_len)
        .ok_or_else(|| "NPY header length overflow".to_string())?;
    let header_bytes = raw
        .get(header_start..data_start)
        .ok_or_else(|| "truncated NPY header".to_string())?;
    let header =
        std::str::from_utf8(header_bytes).map_err(|_| "non-UTF-8 NPY header".to_string())?;

    // Extract `'descr': '<val>'`
    let descr_key = header
        .find("'descr'")
        .ok_or_else(|| format!("missing descr in NPY header: {header}"))?;
    let after_colon = &header[descr_key + 7..];
    let q1 = after_colon
        .find('\'')
        .ok_or_else(|| format!("malformed descr in NPY header: {header}"))?;
    let rest = &after_colon[q1 + 1..];
    let q2 = rest
        .find('\'')
        .ok_or_else(|| format!("unterminated descr in NPY header: {header}"))?;
    let descr = rest[..q2].to_string();

    // Extract `'shape': (...)`
    let shape_key = header
        .find("'shape'")
        .ok_or_else(|| format!("missing shape in NPY header: {header}"))?;
    let s_after = &header[shape_key + 7..];
    let p1 = s_after
        .find('(')
        .ok_or_else(|| format!("malformed shape in NPY header: {header}"))?;
    let s_rest = &s_after[p1 + 1..];
    let p2 = s_rest
        .find(')')
        .ok_or_else(|| format!("unterminated shape in NPY header: {header}"))?;
    let inner = s_rest[..p2].trim();
    let mut shape = Vec::new();
    if !inner.is_empty() {
        for part in inner.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                let d: usize = trimmed
                    .parse()
                    .map_err(|_| format!("invalid shape dim '{trimmed}' in NPY header"))?;
                shape.push(d);
            }
        }
    }

    Ok((descr, shape, &raw[data_start..]))
}

fn decode_npy_f32(raw: &[u8]) -> Result<(Vec<usize>, Vec<f32>), String> {
    let (descr, shape, payload) = parse_npy(raw)?;
    if descr != "<f4" {
        return Err(format!("expected '<f4' NPY array, got '{descr}'"));
    }
    let count: usize = shape.iter().product();
    if payload.len() != count * 4 {
        return Err(format!(
            "f32 NPY payload length mismatch: expected {}, got {}",
            count * 4,
            payload.len()
        ));
    }
    #[cfg(target_endian = "little")]
    let vals = {
        let mut v = vec![0.0f32; count];
        if !payload.is_empty() {
            // SAFETY: `payload.len() == count * 4`, non-overlapping with `v`, and on
            // little-endian platforms `<f4` bytes copy directly into `[f32]`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    payload.as_ptr(),
                    v.as_mut_ptr() as *mut u8,
                    payload.len(),
                );
            }
        }
        v
    };
    #[cfg(not(target_endian = "little"))]
    let vals = {
        let mut v = Vec::with_capacity(count);
        for chunk in payload.chunks_exact(4) {
            v.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        v
    };
    Ok((shape, vals))
}

fn decode_npy_u8(raw: &[u8]) -> Result<(Vec<usize>, Vec<u8>), String> {
    let (descr, shape, payload) = parse_npy(raw)?;
    if descr != "|u1" {
        return Err(format!("expected '|u1' NPY array, got '{descr}'"));
    }
    let count: usize = shape.iter().product();
    if payload.len() != count {
        return Err(format!(
            "u8 NPY payload length mismatch: expected {count}, got {}",
            payload.len()
        ));
    }
    Ok((shape, payload.to_vec()))
}

fn decode_npy_meta_json(raw: &[u8]) -> Result<Value, String> {
    let (descr, _shape, payload) = parse_npy(raw)?;
    if !descr.starts_with("|S") {
        return Err(format!("expected '|S*' meta NPY scalar, got '{descr}'"));
    }
    let trimmed = match payload.iter().rposition(|&b| b != 0) {
        Some(idx) => &payload[..=idx],
        None => &[],
    };
    let s = std::str::from_utf8(trimmed).map_err(|e| format!("invalid UTF-8 in meta.npy: {e}"))?;
    serde_json::from_str(s).map_err(|e| format!("parse meta.npy JSON: {e}"))
}

struct PartialResumeState {
    broad_slots: Vec<Option<Arc<LabeledRow>>>,
    rollout_slots: Vec<Option<Arc<LabeledRow>>>,
    completed_broad: usize,
    completed_hard: usize,
    prior_elapsed_s: f64,
    prior_upgraded_3ply_cubes: usize,
}

fn parse_optional_index_list(
    meta: &Value,
    field: &str,
    expected_len: usize,
    max_len: usize,
) -> Result<Option<Vec<usize>>, String> {
    let Some(arr_val) = meta.get(field) else {
        return Ok(None);
    };
    let arr = arr_val
        .as_array()
        .ok_or_else(|| format!("partial meta '{field}' is not an array"))?;
    if arr.len() != expected_len {
        return Err(format!(
            "partial meta '{field}' length {} != expected {expected_len}",
            arr.len()
        ));
    }
    let mut out = Vec::with_capacity(expected_len);
    for v in arr {
        let idx = v
            .as_u64()
            .ok_or_else(|| format!("non-integer index in partial meta '{field}'"))?
            as usize;
        if idx >= max_len {
            return Err(format!(
                "partial meta '{field}' index {idx} out of bounds (max {max_len})"
            ));
        }
        out.push(idx);
    }
    Ok(Some(out))
}

fn load_partial_resume(
    path: &Path,
    config: &CheckpointConfig,
    max_broad: usize,
    max_rollout: usize,
) -> Result<PartialResumeState, String> {
    let entries = read_uncompressed_npz(path)?;
    let meta = decode_npy_meta_json(
        entries
            .get("meta.npy")
            .ok_or_else(|| "partial npz missing meta.npy".to_string())?,
    )?;

    let mode = config.mode;
    let expected_seed = config.seed;
    if let Some(saved) = meta.get("checkpoint_config") {
        config.validate(saved.clone())?;
    } else {
        // Earlier NPZ files stored only some parameters. Pre-sibling banks
        // always used non-sibling mining. Also verify the actual slots below.
        let teacher = meta["teacher"]
            .as_str()
            .ok_or("missing legacy teacher path")?;
        if Path::new(teacher) != config.teacher_path
            && !matches!(
                (fs::canonicalize(teacher), fs::canonicalize(&config.teacher_path)),
                (Ok(saved), Ok(current)) if saved == current
            )
        {
            return Err("incompatible legacy partial bank: restore the original teacher".into());
        }
        let siblings = meta
            .get("include_siblings")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if config.trapped_contact
            || siblings != config.include_siblings
            || (siblings && meta["sibling_top_k"].as_u64() != Some(config.sibling_top_k as u64))
            || meta["planned_broad"].as_u64() != Some(max_broad as u64)
            || meta["planned_hard"]
                .as_u64()
                .zip(meta["planned_rivals"].as_u64())
                .and_then(|(a, b)| a.checked_add(b))
                != Some(max_rollout as u64)
            || meta["hard_weight"].as_f64().map(|w| (w as f32).to_bits())
                != Some(config.hard_weight_bits)
            || meta["explore_prob"].as_f64() != Some(f64::from_bits(config.explore_prob_bits))
            || meta["rollout"]["trials"].as_u64() != Some(config.rollout_trials.into())
            || meta["rollout"]["truncate_plies"].as_u64() != Some(config.rollout_truncate.into())
            || meta["rollout"]["vr_plies"].as_u64() != Some(config.rollout_vr_plies.into())
        {
            return Err(
                "incompatible legacy partial bank: restore original mining and rollout options"
                    .into(),
            );
        }
    }
    let saved_mode = meta
        .get("mode")
        .and_then(Value::as_str)
        .ok_or_else(|| "partial meta missing 'mode'".to_string())?;
    if saved_mode != mode.as_str() {
        return Err(format!(
            "partial npz mode '{saved_mode}' does not match --mode '{}'",
            mode.as_str()
        ));
    }
    let saved_seed = meta
        .get("seed")
        .and_then(Value::as_u64)
        .ok_or_else(|| "partial meta missing 'seed'".to_string())?;
    if saved_seed != expected_seed {
        return Err(format!(
            "partial npz seed {saved_seed} does not match --seed {expected_seed}"
        ));
    }

    let completed_broad =
        meta.get("completed_broad")
            .and_then(Value::as_u64)
            .ok_or_else(|| "partial meta missing 'completed_broad'".to_string())? as usize;
    let completed_hard =
        meta.get("completed_hard")
            .and_then(Value::as_u64)
            .ok_or_else(|| "partial meta missing 'completed_hard'".to_string())? as usize;
    let prior_elapsed_s = meta.get("elapsed_s").and_then(Value::as_f64).unwrap_or(0.0);
    let prior_upgraded_3ply_cubes = meta
        .get("upgraded_3ply_cubes")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;

    if completed_broad > max_broad || completed_hard > max_rollout {
        return Err(format!(
            "partial npz progress (broad={completed_broad}, hard+rival={completed_hard}) exceeds mined targets ({max_broad}, {max_rollout})"
        ));
    }

    let broad_indices =
        parse_optional_index_list(&meta, "completed_broad_indices", completed_broad, max_broad)?;
    let hard_indices =
        parse_optional_index_list(&meta, "completed_hard_indices", completed_hard, max_rollout)?;

    let (x_shape, x_vals) = decode_npy_f32(
        entries
            .get("x.npy")
            .ok_or_else(|| "partial npz missing x.npy".to_string())?,
    )?;
    let (tgt_shape, tgt_vals) = decode_npy_f32(
        entries
            .get("tgt.npy")
            .ok_or_else(|| "partial npz missing tgt.npy".to_string())?,
    )?;
    let (w_shape, w_vals) = decode_npy_f32(
        entries
            .get("w.npy")
            .ok_or_else(|| "partial npz missing w.npy".to_string())?,
    )?;
    let (tag_shape, tag_vals) = decode_npy_u8(
        entries
            .get("tag.npy")
            .ok_or_else(|| "partial npz missing tag.npy".to_string())?,
    )?;

    let feat_dim = mode.feature_dim();
    let n_rows = completed_broad + completed_hard;
    if x_shape != vec![n_rows, feat_dim] {
        return Err(format!(
            "partial x.npy shape {x_shape:?} != expected [{n_rows}, {feat_dim}]"
        ));
    }
    let expected_tgt_shape = match mode {
        BankMode::Cubeful => vec![n_rows],
        BankMode::Prob5 => vec![n_rows, 5],
    };
    if tgt_shape != expected_tgt_shape {
        return Err(format!(
            "partial tgt.npy shape {tgt_shape:?} != expected {expected_tgt_shape:?}"
        ));
    }
    if w_shape != vec![n_rows] || tag_shape != vec![n_rows] {
        return Err(format!(
            "partial w/tag shapes ({w_shape:?}, {tag_shape:?}) != [{n_rows}]"
        ));
    }

    let mut all_rows: Vec<Arc<LabeledRow>> = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        let mut x = [0.0f32; MAX_FEAT_DIM];
        x[..feat_dim].copy_from_slice(&x_vals[i * feat_dim..(i + 1) * feat_dim]);
        let (tgt_scalar, tgt_prob5) = match mode {
            BankMode::Cubeful => (tgt_vals[i], [0.0; 5]),
            BankMode::Prob5 => {
                let b = i * 5;
                (
                    0.0,
                    [
                        tgt_vals[b],
                        tgt_vals[b + 1],
                        tgt_vals[b + 2],
                        tgt_vals[b + 3],
                        tgt_vals[b + 4],
                    ],
                )
            }
        };
        all_rows.push(Arc::new(LabeledRow {
            x,
            tgt_scalar,
            tgt_prob5,
            w: w_vals[i],
            tag: tag_vals[i],
            upgraded_3ply_cube: false,
        }));
    }

    let rollout_rows = all_rows.split_off(completed_broad);
    let broad_rows = all_rows;

    let mut broad_slots: Vec<Option<Arc<LabeledRow>>> = vec![None; max_broad];
    for (row_i, row) in broad_rows.into_iter().enumerate() {
        let slot_idx = broad_indices.as_ref().map_or(row_i, |idxs| idxs[row_i]);
        if broad_slots[slot_idx].is_some() {
            return Err(format!("duplicate broad resume index {slot_idx}"));
        }
        broad_slots[slot_idx] = Some(row);
    }

    let mut rollout_slots: Vec<Option<Arc<LabeledRow>>> = vec![None; max_rollout];
    for (row_i, row) in rollout_rows.into_iter().enumerate() {
        let slot_idx = hard_indices.as_ref().map_or(row_i, |idxs| idxs[row_i]);
        if rollout_slots[slot_idx].is_some() {
            return Err(format!("duplicate hard resume index {slot_idx}"));
        }
        rollout_slots[slot_idx] = Some(row);
    }

    Ok(PartialResumeState {
        broad_slots,
        rollout_slots,
        completed_broad,
        completed_hard,
        prior_elapsed_s,
        prior_upgraded_3ply_cubes,
    })
}

/// Collect completed rows in deterministic ascending `abs_idx` order.
/// Returns `(rows, sparse_indices)` where `sparse_indices` is `None` when the
/// completed rows form a contiguous prefix `0..rows.len()`.
fn collect_completed_slots(
    slots: &[Option<Arc<LabeledRow>>],
) -> (Vec<Arc<LabeledRow>>, Option<Vec<usize>>) {
    let mut rows = Vec::new();
    let mut indices = Vec::new();
    let mut is_contiguous_prefix = true;
    for (abs_idx, slot) in slots.iter().enumerate() {
        if let Some(row) = slot {
            if abs_idx != rows.len() {
                is_contiguous_prefix = false;
            }
            rows.push(Arc::clone(row));
            indices.push(abs_idx);
        }
    }
    if is_contiguous_prefix {
        (rows, None)
    } else {
        (rows, Some(indices))
    }
}

// ============================================================================
// Append-Only O(delta) Checkpoint Shard Journal (Eliminates O(N^2) NPZ Rewrites)
// ============================================================================

struct ShardRecord {
    is_rollout: bool,
    abs_idx: usize,
    row: Arc<LabeledRow>,
}

fn append_checkpoint_shard(
    path: &Path,
    config: &CheckpointConfig,
    records: &[ShardRecord],
) -> Result<(), String> {
    if records.is_empty() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create shard dir '{}': {e}", parent.display()))?;
        }
    }
    let need_header = !path.exists() || fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open shard journal '{}': {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);

    let mode = config.mode;
    let feat_dim = mode.feature_dim();

    if need_header {
        let metadata = serde_json::to_vec(config).map_err(|e| e.to_string())?;
        w.write_all(SHARD_MAGIC)
            .and_then(|_| w.write_all(&SHARD_VERSION.to_le_bytes()))
            .and_then(|_| w.write_all(&(metadata.len() as u32).to_le_bytes()))
            .and_then(|_| w.write_all(&metadata))
            .map_err(|e| format!("write shard header: {e}"))?;
    }

    // Build chunk payload into a compact buffer (only `records.len()` delta rows), compute CRC32,
    // and write `[n_records: u32][payload_len: u32][crc32: u32][payload]`.
    let tgt_floats = match mode {
        BankMode::Cubeful => 1usize,
        BankMode::Prob5 => 5usize,
    };
    let rec_bytes = 1 + 4 + 1 + 1 + 4 + (tgt_floats + feat_dim) * 4;
    let mut payload = Vec::with_capacity(records.len() * rec_bytes);
    for rec in records {
        payload.push(u8::from(rec.is_rollout));
        payload.extend_from_slice(&(rec.abs_idx as u32).to_le_bytes());
        payload.push(u8::from(rec.row.upgraded_3ply_cube));
        payload.push(rec.row.tag);
        payload.extend_from_slice(&rec.row.w.to_le_bytes());
        match mode {
            BankMode::Cubeful => payload.extend_from_slice(&rec.row.tgt_scalar.to_le_bytes()),
            BankMode::Prob5 => {
                #[cfg(target_endian = "little")]
                payload.extend_from_slice(f32_slice_as_le_bytes(&rec.row.tgt_prob5));
                #[cfg(not(target_endian = "little"))]
                for &v in &rec.row.tgt_prob5 {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let xs = rec.row.x_slice(feat_dim);
        #[cfg(target_endian = "little")]
        payload.extend_from_slice(f32_slice_as_le_bytes(xs));
        #[cfg(not(target_endian = "little"))]
        for &v in xs {
            payload.extend_from_slice(&v.to_le_bytes());
        }
    }

    let n_rec = u32::try_from(records.len()).map_err(|_| "shard chunk too large".to_string())?;
    let plen = u32::try_from(payload.len()).map_err(|_| "shard payload too large".to_string())?;
    let crc = crc32(&payload);
    w.write_all(&n_rec.to_le_bytes())
        .and_then(|_| w.write_all(&plen.to_le_bytes()))
        .and_then(|_| w.write_all(&crc.to_le_bytes()))
        .and_then(|_| w.write_all(&payload))
        .and_then(|_| w.flush())
        .map_err(|e| format!("write shard chunk: {e}"))?;
    Ok(())
}

/// Replay valid complete chunks from `<out>.partial.shards` on top of `broad_slots`/`rollout_slots`.
/// Tolerates a truncated/corrupt trailing chunk (e.g. abrupt SIGKILL/power loss) cleanly.
#[allow(clippy::too_many_arguments)]
fn replay_checkpoint_shards(
    path: &Path,
    config: &CheckpointConfig,
    broad_slots: &mut [Option<Arc<LabeledRow>>],
    rollout_slots: &mut [Option<Arc<LabeledRow>>],
    broad_completed: &mut usize,
    rollout_completed: &mut usize,
    upgraded_3ply_cubes: &mut usize,
) -> Result<usize, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("read shard journal '{}': {e}", path.display()))?;
    if bytes.len() < 16 || &bytes[0..8] != SHARD_MAGIC {
        return Err(format!(
            "invalid shard journal magic in '{}'",
            path.display()
        ));
    }
    let version = read_u32_le(&bytes, 8)?;
    let mode = config.mode;
    let feat_dim = mode.feature_dim();
    let mut pos = match version {
        SHARD_VERSION => {
            let end = 16 + read_u32_le(&bytes, 12)? as usize;
            let header = bytes.get(16..end).ok_or("truncated shard configuration")?;
            config.validate(
                serde_json::from_slice(header)
                    .map_err(|e| format!("invalid shard configuration: {e}"))?,
            )?;
            end
        }
        1 => {
            if bytes.len() < 28
                || bytes[12] != u8::from(mode == BankMode::Prob5)
                || bytes[16..24] != config.seed.to_le_bytes()
                || read_u32_le(&bytes, 24)? as usize != feat_dim
            {
                return Err("incompatible legacy shard mode, seed or feature count".into());
            }
            28
        }
        _ => return Err(format!("unsupported shard journal version {version}")),
    };

    let tgt_floats = match mode {
        BankMode::Cubeful => 1usize,
        BankMode::Prob5 => 5usize,
    };
    let rec_bytes = 1 + 4 + 1 + 1 + 4 + (tgt_floats + feat_dim) * 4;
    let mut replayed = 0usize;

    while pos + 12 <= bytes.len() {
        let n_rec = read_u32_le(&bytes, pos)? as usize;
        let plen = read_u32_le(&bytes, pos + 4)? as usize;
        let expected_crc = read_u32_le(&bytes, pos + 8)?;
        let data_start = pos + 12;
        let Some(data_end) = data_start.checked_add(plen) else {
            break;
        };
        if data_end > bytes.len() || plen != n_rec * rec_bytes {
            break; // Truncated tail chunk after crash -> stop safely.
        }
        let payload = &bytes[data_start..data_end];
        if crc32(payload) != expected_crc {
            break; // Corrupt tail chunk -> stop safely.
        }

        let mut rpos = 0usize;
        for _ in 0..n_rec {
            let is_rollout = payload[rpos] != 0;
            let abs_idx = read_u32_le(payload, rpos + 1)? as usize;
            let upgraded = payload[rpos + 5] != 0;
            let tag = payload[rpos + 6];
            let w = f32::from_le_bytes([
                payload[rpos + 7],
                payload[rpos + 8],
                payload[rpos + 9],
                payload[rpos + 10],
            ]);
            let mut foff = rpos + 11;
            let (tgt_scalar, tgt_prob5) = match mode {
                BankMode::Cubeful => {
                    let v = f32::from_le_bytes([
                        payload[foff],
                        payload[foff + 1],
                        payload[foff + 2],
                        payload[foff + 3],
                    ]);
                    foff += 4;
                    (v, [0.0; 5])
                }
                BankMode::Prob5 => {
                    let mut p = [0.0f32; 5];
                    for slot in &mut p {
                        *slot = f32::from_le_bytes([
                            payload[foff],
                            payload[foff + 1],
                            payload[foff + 2],
                            payload[foff + 3],
                        ]);
                        foff += 4;
                    }
                    (0.0, p)
                }
            };
            let mut x = [0.0f32; MAX_FEAT_DIM];
            #[cfg(target_endian = "little")]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    payload.as_ptr().add(foff),
                    x.as_mut_ptr() as *mut u8,
                    feat_dim * 4,
                );
            }
            #[cfg(not(target_endian = "little"))]
            for slot in x.iter_mut().take(feat_dim) {
                *slot = f32::from_le_bytes([
                    payload[foff],
                    payload[foff + 1],
                    payload[foff + 2],
                    payload[foff + 3],
                ]);
                foff += 4;
            }
            let row = Arc::new(LabeledRow {
                x,
                tgt_scalar,
                tgt_prob5,
                w,
                tag,
                upgraded_3ply_cube: upgraded,
            });
            let slot_count = if is_rollout {
                rollout_slots.len()
            } else {
                broad_slots.len()
            };
            if abs_idx >= slot_count {
                return Err(format!("shard index {abs_idx} exceeds mined positions"));
            }
            if is_rollout {
                if rollout_slots[abs_idx].is_none() {
                    rollout_slots[abs_idx] = Some(row);
                    *rollout_completed += 1;
                    replayed += 1;
                }
            } else if broad_slots[abs_idx].is_none() {
                broad_slots[abs_idx] = Some(row);
                *broad_completed += 1;
                if upgraded {
                    *upgraded_3ply_cubes += 1;
                }
                replayed += 1;
            }
            rpos += rec_bytes;
        }
        pos = data_end;
    }

    Ok(replayed)
}

/// Stream-write an uncompressed `.npz` archive directly from `LabeledRow` slices through a
/// 1 MiB `BufWriter` using incremental CRC32 — ZERO `x_flat` / `x_npy` RAM copies!
#[allow(clippy::too_many_arguments)]
fn save_bank_npz(
    path: &Path,
    args: &CliArgs,
    config: &CheckpointConfig,
    model: &Model,
    broad_rows: &[Arc<LabeledRow>],
    broad_indices: Option<&[usize]>,
    rollout_rows: &[Arc<LabeledRow>],
    rollout_indices: Option<&[usize]>,
    total_broad_planned: usize,
    total_hard_planned: usize,
    total_rivals_planned: usize,
    upgraded_3ply_cubes: usize,
    games_played: usize,
    mine_s: f64,
    broad_s: f64,
    hard_s: f64,
    elapsed_s: f64,
    is_partial: bool,
) -> Result<[usize; 6], String> {
    let feat_dim = args.mode.feature_dim();
    let total_rows = broad_rows.len() + rollout_rows.len();

    let mut tag_counts = [0usize; 6];
    for row in broad_rows.iter().chain(rollout_rows.iter()) {
        if (row.tag as usize) < tag_counts.len() {
            tag_counts[row.tag as usize] += 1;
        }
    }

    let hidden_sizes: Vec<usize> = model.hidden_sizes().to_vec();
    let completed_broad = broad_rows.len();
    let completed_hard = rollout_rows.len();
    let hard_rows_written =
        tag_counts[TAG_HARD_CONTACT as usize] + tag_counts[TAG_HARD_CUBE as usize];
    let rival_rows_written = tag_counts[TAG_RIVAL_CANDIDATE as usize];

    let mut meta_val = json!({
        "teacher": args.model.display().to_string(),
        "mode": args.mode.as_str(),
        "game_mode": args.mode.game_mode_str(),
        "output_mode": args.mode.output_mode_str(),
        "encoder": model.encoder_name(),
        "hidden_sizes": hidden_sizes,
        "input_size": model.input_size(),
        "partial": is_partial,
        "completed_broad": completed_broad,
        "completed_hard": completed_hard,
        "planned_broad": total_broad_planned,
        "planned_hard": total_hard_planned,
        "planned_rivals": total_rivals_planned,
        "total_rows": total_rows,
        "broad_rows": completed_broad,
        "hard_rows": hard_rows_written,
        "rival_rows": rival_rows_written,
        "sibling_anchor_rows": tag_counts[TAG_SIBLING_ANCHOR as usize],
        "include_siblings": args.include_siblings,
        "sibling_top_k": args.sibling_top_k,
        "upgraded_3ply_cubes": upgraded_3ply_cubes,
        "tag_counts": {
            "broad_checker": tag_counts[TAG_BROAD_CHECKER as usize],
            "broad_cube": tag_counts[TAG_BROAD_CUBE as usize],
            "hard_contact": tag_counts[TAG_HARD_CONTACT as usize],
            "hard_cube": tag_counts[TAG_HARD_CUBE as usize],
            "rival_candidate": tag_counts[TAG_RIVAL_CANDIDATE as usize],
            "sibling_anchor": tag_counts[TAG_SIBLING_ANCHOR as usize],
        },
        "hard_weight": args.hard_weight,
        "rollout": {
            "trials": args.rollout_trials,
            "truncate_plies": args.rollout_truncate,
            "vr_plies": args.rollout_vr_plies,
            "playout_plies": 0,
            "stratified": true,
        },
        "explore_prob": args.explore_prob,
        "trapped_contact": args.trapped_contact,
        "extreme_sample": config.extreme_sample,
        "pre_bearoff": config.pre_bearoff,
        "games_played": games_played,
        "threads": args.threads,
        "seed": args.seed,
        "mine_s": mine_s,
        "broad_s": broad_s,
        "hard_s": hard_s,
        "elapsed_s": elapsed_s,
    });
    if is_partial {
        if let Some(obj) = meta_val.as_object_mut() {
            obj.insert("checkpoint_config".into(), json!(config));
            if let Some(idxs) = broad_indices {
                obj.insert("completed_broad_indices".to_string(), json!(idxs));
            }
            if let Some(idxs) = rollout_indices {
                obj.insert("completed_hard_indices".to_string(), json!(idxs));
            }
        }
    }
    let meta_json = meta_val.to_string();

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create output dir '{}': {e}", parent.display()))?;
        }
    }

    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(".tmp.{}", std::process::id()));
    let tmp_path = PathBuf::from(tmp_os);

    let file = File::create(&tmp_path)
        .map_err(|e| format!("create temp npz '{}': {e}", tmp_path.display()))?;
    let mut w = BufWriter::with_capacity(1024 * 1024, file);
    let mut cd_entries: Vec<ZipCdEntry> = Vec::with_capacity(5);
    let mut offset: u64 = 0;

    // 1. x.npy — incremental CRC32 + direct row-slice streaming (0 extra RAM copy!).
    let x_hdr = build_npy_header("<f4", &[total_rows, feat_dim]);
    let mut x_crc = crc32_update(0xFFFF_FFFFu32, &x_hdr);
    for row in broad_rows.iter().chain(rollout_rows.iter()) {
        #[cfg(target_endian = "little")]
        {
            x_crc = crc32_update(x_crc, f32_slice_as_le_bytes(row.x_slice(feat_dim)));
        }
        #[cfg(not(target_endian = "little"))]
        for &v in row.x_slice(feat_dim) {
            x_crc = crc32_update(x_crc, &v.to_le_bytes());
        }
    }
    let x_size = (x_hdr.len() as u64) + (total_rows as u64) * (feat_dim as u64) * 4;
    write_zip_local_header(
        &mut w,
        "x.npy",
        !x_crc,
        x_size,
        &mut offset,
        &mut cd_entries,
    )?;
    w.write_all(&x_hdr)
        .map_err(|e| format!("write x.npy header: {e}"))?;
    for row in broad_rows.iter().chain(rollout_rows.iter()) {
        #[cfg(target_endian = "little")]
        w.write_all(f32_slice_as_le_bytes(row.x_slice(feat_dim)))
            .map_err(|e| format!("write x.npy row: {e}"))?;
        #[cfg(not(target_endian = "little"))]
        for &v in row.x_slice(feat_dim) {
            w.write_all(&v.to_le_bytes())
                .map_err(|e| format!("write x.npy row: {e}"))?;
        }
    }

    // 2. tgt.npy — incremental CRC32 + direct streaming.
    let (tgt_hdr, tgt_cols) = match args.mode {
        BankMode::Cubeful => (build_npy_header("<f4", &[total_rows]), 1usize),
        BankMode::Prob5 => (build_npy_header("<f4", &[total_rows, 5]), 5usize),
    };
    let mut tgt_crc = crc32_update(0xFFFF_FFFFu32, &tgt_hdr);
    for row in broad_rows.iter().chain(rollout_rows.iter()) {
        match args.mode {
            BankMode::Cubeful => {
                tgt_crc = crc32_update(tgt_crc, &row.tgt_scalar.to_le_bytes());
            }
            BankMode::Prob5 => {
                #[cfg(target_endian = "little")]
                {
                    tgt_crc = crc32_update(tgt_crc, f32_slice_as_le_bytes(&row.tgt_prob5));
                }
                #[cfg(not(target_endian = "little"))]
                for &v in &row.tgt_prob5 {
                    tgt_crc = crc32_update(tgt_crc, &v.to_le_bytes());
                }
            }
        }
    }
    let tgt_size = (tgt_hdr.len() as u64) + (total_rows as u64) * (tgt_cols as u64) * 4;
    write_zip_local_header(
        &mut w,
        "tgt.npy",
        !tgt_crc,
        tgt_size,
        &mut offset,
        &mut cd_entries,
    )?;
    w.write_all(&tgt_hdr)
        .map_err(|e| format!("write tgt.npy header: {e}"))?;
    for row in broad_rows.iter().chain(rollout_rows.iter()) {
        match args.mode {
            BankMode::Cubeful => w
                .write_all(&row.tgt_scalar.to_le_bytes())
                .map_err(|e| format!("write tgt.npy: {e}"))?,
            BankMode::Prob5 => {
                #[cfg(target_endian = "little")]
                w.write_all(f32_slice_as_le_bytes(&row.tgt_prob5))
                    .map_err(|e| format!("write tgt.npy: {e}"))?;
                #[cfg(not(target_endian = "little"))]
                for &v in &row.tgt_prob5 {
                    w.write_all(&v.to_le_bytes())
                        .map_err(|e| format!("write tgt.npy: {e}"))?;
                }
            }
        }
    }

    // 3. w.npy — incremental CRC32 + direct streaming.
    let w_hdr = build_npy_header("<f4", &[total_rows]);
    let mut w_crc = crc32_update(0xFFFF_FFFFu32, &w_hdr);
    for row in broad_rows.iter().chain(rollout_rows.iter()) {
        w_crc = crc32_update(w_crc, &row.w.to_le_bytes());
    }
    let w_size = (w_hdr.len() as u64) + (total_rows as u64) * 4;
    write_zip_local_header(
        &mut w,
        "w.npy",
        !w_crc,
        w_size,
        &mut offset,
        &mut cd_entries,
    )?;
    w.write_all(&w_hdr)
        .map_err(|e| format!("write w.npy header: {e}"))?;
    for row in broad_rows.iter().chain(rollout_rows.iter()) {
        w.write_all(&row.w.to_le_bytes())
            .map_err(|e| format!("write w.npy: {e}"))?;
    }

    // 4. tag.npy — incremental CRC32 + direct streaming.
    let tag_hdr = build_npy_header("|u1", &[total_rows]);
    let mut tag_crc = crc32_update(0xFFFF_FFFFu32, &tag_hdr);
    for row in broad_rows.iter().chain(rollout_rows.iter()) {
        tag_crc = crc32_update(tag_crc, &[row.tag]);
    }
    let tag_size = (tag_hdr.len() as u64) + (total_rows as u64);
    write_zip_local_header(
        &mut w,
        "tag.npy",
        !tag_crc,
        tag_size,
        &mut offset,
        &mut cd_entries,
    )?;
    w.write_all(&tag_hdr)
        .map_err(|e| format!("write tag.npy header: {e}"))?;
    for row in broad_rows.iter().chain(rollout_rows.iter()) {
        w.write_all(&[row.tag])
            .map_err(|e| format!("write tag.npy: {e}"))?;
    }

    // 5. meta.npy — small JSON scalar.
    let meta_npy = make_npy_utf8_bytes(&meta_json);
    let meta_crc = crc32(&meta_npy);
    write_zip_local_header(
        &mut w,
        "meta.npy",
        meta_crc,
        meta_npy.len() as u64,
        &mut offset,
        &mut cd_entries,
    )?;
    w.write_all(&meta_npy)
        .map_err(|e| format!("write meta.npy: {e}"))?;

    finish_zip_stream(&mut w, offset, &cd_entries)?;
    drop(w);

    fs::rename(&tmp_path, path).map_err(|e| {
        format!(
            "rename '{}' -> '{}': {e}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(tag_counts)
}

// ============================================================================
// Non-Blocking Background Append-Only Shard Checkpointer (O(N) Total I/O)
// ============================================================================

struct ShardFlushJob {
    shards_path: PathBuf,
    records: Vec<ShardRecord>,
    completed_broad: usize,
    completed_hard: usize,
    total_broad_planned: usize,
    total_rollout_planned: usize,
    total_items: usize,
    elapsed_s: f64,
    phase: &'static str,
    logger: Arc<MetricsLogger>,
}

struct CheckpointerState {
    queue: Vec<ShardFlushJob>,
    in_flight: bool,
    shutdown: bool,
    last_error: Option<String>,
}

struct AsyncCheckpointer {
    shared: Arc<(Mutex<CheckpointerState>, Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl AsyncCheckpointer {
    fn spawn(config: CheckpointConfig) -> Result<Self, String> {
        let shared = Arc::new((
            Mutex::new(CheckpointerState {
                queue: Vec::new(),
                in_flight: false,
                shutdown: false,
                last_error: None,
            }),
            Condvar::new(),
        ));
        let worker_shared = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("label-bank-ckpt".to_string())
            .spawn(move || {
                let (mtx, cvar) = &*worker_shared;
                loop {
                    let jobs = {
                        let mut st = mtx.lock().unwrap();
                        while st.queue.is_empty() && !st.shutdown {
                            st = cvar.wait(st).unwrap();
                        }
                        if !st.queue.is_empty() {
                            st.in_flight = true;
                            std::mem::take(&mut st.queue)
                        } else {
                            break;
                        }
                    };

                    for job in jobs {
                        let res = append_checkpoint_shard(
                            &job.shards_path,
                            &config,
                            &job.records,
                        );
                        match res {
                            Ok(()) => {
                                let done_broad = job.completed_broad;
                                let done_hard = job.completed_hard;
                                job.logger.emit(
                                    "checkpoint",
                                    json!({
                                        "kind": "shard",
                                        "phase": job.phase,
                                        "path": job.shards_path.display().to_string(),
                                        "resume_state_path": job.shards_path.display().to_string(),
                                        "completed_broad": done_broad,
                                        "completed_hard": done_hard,
                                        "items": done_broad + done_hard,
                                        "total_items": job.total_items,
                                        "elapsed_s": job.elapsed_s,
                                    }),
                                );
                                eprintln!(
                                    "checkpoint shard appended: {} (+{} rows; broad={done_broad}/{}, hard+rival={done_hard}/{})",
                                    job.shards_path.display(),
                                    job.records.len(),
                                    job.total_broad_planned,
                                    job.total_rollout_planned,
                                );
                            }
                            Err(e) => {
                                let mut st = mtx.lock().unwrap();
                                if st.last_error.is_none() {
                                    st.last_error = Some(e);
                                }
                            }
                        }
                    }

                    let mut st = mtx.lock().unwrap();
                    st.in_flight = false;
                    cvar.notify_all();
                }
            })
            .map_err(|e| format!("spawn async checkpointer thread: {e}"))?;
        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    /// Enqueue an O(delta) append-only shard flush without blocking compute threads.
    fn submit(&self, job: ShardFlushJob) {
        let (mtx, cvar) = &*self.shared;
        let mut st = mtx.lock().unwrap();
        st.queue.push(job);
        cvar.notify_one();
    }

    /// Wait for any in-flight or queued shard writes to complete.
    fn flush(&self) -> Result<(), String> {
        let (mtx, cvar) = &*self.shared;
        let mut st = mtx.lock().unwrap();
        while !st.queue.is_empty() || st.in_flight {
            st = cvar.wait(st).unwrap();
        }
        if let Some(err) = st.last_error.take() {
            return Err(err);
        }
        Ok(())
    }

    /// Drain all queued writes and join the background I/O thread cleanly.
    fn finish(mut self) -> Result<(), String> {
        let res = self.flush();
        {
            let (mtx, cvar) = &*self.shared;
            let mut st = mtx.lock().unwrap();
            st.shutdown = true;
            cvar.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        res
    }
}

impl Drop for AsyncCheckpointer {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            {
                let (mtx, cvar) = &*self.shared;
                let mut st = mtx.lock().unwrap();
                st.shutdown = true;
                cvar.notify_all();
            }
            let _ = h.join();
        }
    }
}

// ============================================================================
// Main Orchestrator
// ============================================================================

fn run() -> Result<(), String> {
    install_signal_handlers();
    run_with_args(parse_args()?)
}

fn run_with_args(args: CliArgs) -> Result<(), String> {
    let args = Arc::new(args);
    let t_start = Instant::now();
    let logger = Arc::new(MetricsLogger::new(args.metrics_log.as_deref())?);
    let partial_path = partial_npz_path(&args.out);
    let shards_path = partial_shards_path(&args.out);

    // 1. Load teacher model & validate compatibility with --mode.
    let model = Arc::new(
        Model::load(&args.model)
            .map_err(|e| format!("load model '{}': {e}", args.model.display()))?,
    );
    let expected_kind = match args.mode {
        BankMode::Cubeful => EngineKind::Cubeful,
        BankMode::Prob5 => EngineKind::Prob5,
    };
    if model.kind() != expected_kind {
        return Err(format!(
            "model '{}' has kind {:?}, incompatible with --mode {}",
            args.model.display(),
            model.kind(),
            args.mode.as_str()
        ));
    }

    // 2. Load bearoff store if available.
    let bearoff: Option<Arc<dyn BearoffLookup>> = match &args.bearoff {
        Some(p) if p.exists() => {
            let store = BearoffStore::open(p)
                .map_err(|e| format!("open bearoff '{}': {e}", p.display()))?;
            Some(Arc::new(store))
        }
        Some(p) if args.bearoff_explicit => {
            return Err(format!("bearoff file not found: '{}'", p.display()));
        }
        Some(p) => {
            eprintln!(
                "warn: default bearoff '{}' not found; continuing without bearoff tables",
                p.display()
            );
            None
        }
        None => None,
    };

    let config = CheckpointConfig::new(&args)?;

    // 3. Configure search engine (1 internal thread per outer rayon worker; shared cache
    //    disabled because broad workers each own a compact 512 KiB L2-resident local cache).
    let engine_mode = match args.mode {
        BankMode::Cubeful => EngineMode::Cubeful,
        BankMode::Prob5 => EngineMode::Prob5,
    };
    let mut cfg = SearchConfig::default_for_mode(engine_mode);
    cfg.root_filter = MoveFilter::analysis_2ply_root();
    cfg.level1_filter = MoveFilter::analysis_2ply_l1();
    cfg.clamp_cubeful_leaves = true;
    cfg.board_sanity = true;
    cfg.prob5_bearoff = true;
    cfg.threads = 1;
    cfg.cache_mb = 0;
    cfg.cache_stats = false;

    let mut engine = Engine::from_model_with_config(Arc::clone(&model), engine_mode, cfg)
        .map_err(|e| format!("build engine: {e}"))?;
    if let Some(ref bo) = bearoff {
        engine = engine.with_bearoff(Arc::clone(bo));
    }

    let hidden_sizes: Vec<usize> = model.hidden_sizes().to_vec();
    let est_total_items = args.broad_positions + args.hard_positions;
    logger.emit(
        "run_start",
        json!({
            "game_mode": args.mode.game_mode_str(),
            "output_mode": args.mode.output_mode_str(),
            "mode": args.mode.as_str(),
            "hidden_sizes": hidden_sizes,
            "input_size": model.input_size(),
            "encoder": model.encoder_name(),
            "device": "cpu_neon",
            "workers": args.threads,
            "total_items": est_total_items,
            "broad_positions": args.broad_positions,
            "hard_positions": args.hard_positions,
            "hard_weight": args.hard_weight,
            "rollout_trials": args.rollout_trials,
            "rollout_truncate": args.rollout_truncate,
            "rollout_vr_plies": args.rollout_vr_plies,
            "explore_prob": args.explore_prob,
            "trapped_contact": args.trapped_contact,
            "extreme_sample": config.extreme_sample,
            "pre_bearoff": config.pre_bearoff,
            "include_siblings": args.include_siblings,
            "sibling_top_k": args.sibling_top_k,
            "seed": args.seed,
            "resume": args.resume,
            "checkpoint_every_broad": args.checkpoint_every_broad,
            "checkpoint_every_hard": args.checkpoint_every_hard,
            "base_ckpt": args.model.display().to_string(),
            "save_path": args.out.display().to_string(),
            "partial_path": partial_path.display().to_string(),
            "bearoff": bearoff.as_ref().and(args.bearoff.as_ref()).map(|p| p.display().to_string()),
            "argv": args.raw_argv,
        }),
    );

    eprintln!(
        "label_bank | mode={} model={} hidden={:?} broad={} hard={} siblings={} top_k={} trials={} trunc={} vr={} threads={} seed={} resume={}",
        args.mode.as_str(),
        args.model.display(),
        hidden_sizes,
        args.broad_positions,
        args.hard_positions,
        args.include_siblings,
        args.sibling_top_k,
        args.rollout_trials,
        args.rollout_truncate,
        args.rollout_vr_plies,
        args.threads,
        args.seed,
        args.resume,
    );

    // 4. Build all-core rayon pool upfront (shared across parallel mining & labeling).
    let pool = build_all_core_pool(args.threads)
        .map_err(|e| format!("build thread pool ({} threads): {e}", args.threads))?;

    // 5. Mine from self-play or an explicitly requested synthetic start distribution.
    let t_mine = Instant::now();
    let mined = if args.pre_bearoff {
        pre_bearoff::mine(&engine, args.hard_positions, args.seed)?
    } else {
        mine_positions(
            &pool,
            &engine,
            args.mode,
            args.broad_positions,
            args.hard_positions,
            args.explore_prob,
            args.trapped_contact,
            args.include_siblings,
            args.sibling_top_k,
            args.seed,
            args.extreme_contact,
            t_start,
            &logger,
        )?
    };
    let mine_s = t_mine.elapsed().as_secs_f64();

    if mined.interrupted {
        let elapsed = t_start.elapsed().as_secs_f64();
        logger.emit(
            "run_end",
            json!({
                "status": "interrupted",
                "phase": "mine",
                "elapsed_s": elapsed,
                "items": 0,
                "total_items": est_total_items,
                "mined_broad": mined.broad.len(),
                "mined_hard": mined.hard.len(),
                "games_played": mined.games_played,
                "save_path": args.out.display().to_string(),
            }),
        );
        eprintln!(
            "interrupted cleanly during mining after {} games ({mine_s:.2}s)",
            mined.games_played
        );
        return Ok(());
    }

    let n_broad = mined.broad.len();
    let n_hard = mined.hard.len();
    let n_rivals = mined.rivals.len();
    let mut rollout_items: Vec<MinedItem> = Vec::with_capacity(n_hard + n_rivals);
    rollout_items.extend_from_slice(&mined.hard);
    rollout_items.extend_from_slice(&mined.rivals);
    let n_rollout = rollout_items.len();
    let total_items = n_broad + n_rollout;
    if total_items == 0 {
        return Err("position mining collected 0 items".to_string());
    }

    eprintln!(
        "mined {total_items} items (broad={n_broad}, hard={n_hard}, rivals={n_rivals}) from {} games in {mine_s:.2}s",
        mined.games_played
    );

    // 6. Optional resume from <out>.partial.npz and/or <out>.partial.shards.
    let mut broad_slots: Vec<Option<Arc<LabeledRow>>> = vec![None; n_broad];
    let mut rollout_slots: Vec<Option<Arc<LabeledRow>>> = vec![None; n_rollout];
    let mut broad_completed = 0usize;
    let mut rollout_completed = 0usize;
    let mut prior_elapsed_s = 0.0f64;
    let mut upgraded_3ply_cubes = 0usize;

    if args.resume {
        let mut resumed_any = false;
        if partial_path.exists() {
            let state = load_partial_resume(&partial_path, &config, n_broad, n_rollout)?;
            broad_slots = state.broad_slots;
            rollout_slots = state.rollout_slots;
            broad_completed = state.completed_broad;
            rollout_completed = state.completed_hard;
            prior_elapsed_s = state.prior_elapsed_s;
            upgraded_3ply_cubes = state.prior_upgraded_3ply_cubes;
            resumed_any = true;
            eprintln!(
                "resumed from {}: broad={broad_completed}/{n_broad}, hard+rival={rollout_completed}/{n_rollout} (prior_elapsed={prior_elapsed_s:.2}s)",
                partial_path.display(),
            );
        }
        if shards_path.exists() {
            let replayed = replay_checkpoint_shards(
                &shards_path,
                &config,
                &mut broad_slots,
                &mut rollout_slots,
                &mut broad_completed,
                &mut rollout_completed,
                &mut upgraded_3ply_cubes,
            )?;
            resumed_any = true;
            eprintln!(
                "replayed {replayed} rows from {}: broad={broad_completed}/{n_broad}, hard+rival={rollout_completed}/{n_rollout}",
                shards_path.display(),
            );
        }
        if resumed_any {
            // Legacy journals have no mining recipe. Recheck sparse indices against
            // the actual mined positions before accepting labels or appending data.
            for (slot, item) in broad_slots
                .iter()
                .zip(&mined.broad)
                .chain(rollout_slots.iter().zip(&rollout_items))
            {
                if let Some(row) = slot {
                    let weight = if item.kind.is_rollout() {
                        args.hard_weight
                    } else {
                        item.weight
                    };
                    if row.tag != item.kind.tag()
                        || row.w.to_bits() != weight.to_bits()
                        || row.x
                            != encode_item_features(
                                &item.board,
                                item.cube,
                                item.is_cube_action,
                                args.mode,
                            )
                    {
                        return Err("incompatible checkpoint row: board, tag or weight differs from the original run".into());
                    }
                }
            }
        } else {
            eprintln!(
                "resume requested but '{}' / '{}' not found; starting fresh",
                partial_path.display(),
                shards_path.display(),
            );
        }
    } else if shards_path.exists() {
        let _ = fs::remove_file(&shards_path);
    }

    let resumed_initial = broad_completed + rollout_completed;
    let done_counter = AtomicUsize::new(resumed_initial);
    let last_log = Mutex::new(Instant::now());
    let emit_progress = |phase: &str, force: bool| {
        let done = done_counter.load(Ordering::Relaxed);
        let should_log = force || {
            if let Ok(mut last) = last_log.try_lock() {
                if last.elapsed().as_secs_f64() >= 1.5 {
                    *last = Instant::now();
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if should_log {
            let session_s = t_start.elapsed().as_secs_f64();
            let elapsed_s = prior_elapsed_s + session_s;
            let session_done = done.saturating_sub(resumed_initial);
            let rate = if session_s > 1e-6 && session_done > 0 {
                (session_done as f64) / session_s
            } else if elapsed_s > 1e-6 {
                (done as f64) / elapsed_s
            } else {
                0.0
            };
            let rem = total_items.saturating_sub(done) as f64;
            let eta_s = if rate > 1e-6 { rem / rate } else { 0.0 };
            logger.emit(
                "progress",
                json!({
                    "phase": phase,
                    "items": done,
                    "total_items": total_items,
                    "items_per_sec": rate,
                    "elapsed_s": elapsed_s,
                    "eta_s": eta_s,
                }),
            );
        }
    };

    emit_progress(
        if broad_completed < n_broad {
            "broad"
        } else {
            "hard"
        },
        true,
    );

    let checkpointer = AsyncCheckpointer::spawn(config.clone())?;
    let mut interrupted = stop_requested();

    // 7. Label broad positions continuously with LPT scheduling (`BroadCube` first, sub-sorted
    //    by estimated pip count descending), per-worker 512 KiB L2-resident local caches,
    //    dynamic work-stealing, and O(delta) append-only shard checkpoints.
    let t_broad = Instant::now();
    if !interrupted && broad_completed < n_broad {
        let mut broad_schedule: Vec<usize> =
            (0..n_broad).filter(|&i| broad_slots[i].is_none()).collect();
        // LPT order: BroadCube (2-ply + potential 3-ply upgrade) before BroadChecker,
        // sub-sorted by pip count descending so longest contact searches start first.
        broad_schedule.sort_by_key(|&abs_idx| {
            let tier = match mined.broad[abs_idx].kind {
                LabelKind::BroadCube => 0u8,
                LabelKind::BroadChecker => 1u8,
                LabelKind::SiblingAnchor => 2u8,
                _ => 2u8,
            };
            (
                tier,
                Reverse(estimated_pip_count(&mined.broad[abs_idx].board)),
                abs_idx,
            )
        });

        struct BroadState {
            slots: Vec<Option<Arc<LabeledRow>>>,
            completed: usize,
            upgraded_3ply_cubes: usize,
            pending_shards: Vec<ShardRecord>,
        }

        let broad_state = Mutex::new(BroadState {
            slots: broad_slots,
            completed: broad_completed,
            upgraded_3ply_cubes,
            pending_shards: Vec::with_capacity(args.checkpoint_every_broad.max(1)),
        });

        let n_broad_workers = args.threads.min(broad_schedule.len()).max(1);
        let mut worker_scratches: Vec<SearchScratch> = (0..n_broad_workers)
            .map(|_| {
                engine
                    .new_scratch()
                    .with_local_cache_kb(LocalTranspositionCache::DEFAULT_KB)
            })
            .collect();
        let next_sched = AtomicUsize::new(0);
        let broad_res: Result<(), String> = pool.install(|| {
            worker_scratches
                .par_iter_mut()
                .try_for_each(|scratch| -> Result<(), String> {
                    loop {
                        if stop_requested() {
                            break;
                        }
                        let s_idx = next_sched.fetch_add(1, Ordering::Relaxed);
                        if s_idx >= broad_schedule.len() {
                            break;
                        }
                        let abs_idx = broad_schedule[s_idx];
                        let row =
                            label_broad_item(&engine, args.mode, &mined.broad[abs_idx], scratch)?;
                        let upgraded = row.upgraded_3ply_cube;
                        let row_arc = Arc::new(row);

                        let ckpt_job = {
                            let mut st = broad_state.lock().unwrap();
                            st.slots[abs_idx] = Some(Arc::clone(&row_arc));
                            st.completed += 1;
                            if upgraded {
                                st.upgraded_3ply_cubes += 1;
                            }
                            if args.checkpoint_every_broad > 0 {
                                st.pending_shards.push(ShardRecord {
                                    is_rollout: false,
                                    abs_idx,
                                    row: row_arc,
                                });
                            }
                            if args.checkpoint_every_broad > 0
                                && st.pending_shards.len() >= args.checkpoint_every_broad
                                && (st.completed < n_broad || n_rollout > 0)
                                && !stop_requested()
                            {
                                let records = std::mem::take(&mut st.pending_shards);
                                let elapsed_now = prior_elapsed_s + t_start.elapsed().as_secs_f64();
                                Some(ShardFlushJob {
                                    shards_path: shards_path.clone(),
                                    records,
                                    completed_broad: st.completed,
                                    completed_hard: rollout_completed,
                                    total_broad_planned: n_broad,
                                    total_rollout_planned: n_rollout,
                                    total_items,
                                    elapsed_s: elapsed_now,
                                    phase: "broad",
                                    logger: Arc::clone(&logger),
                                })
                            } else {
                                None
                            }
                        };

                        if let Some(job) = ckpt_job {
                            checkpointer.submit(job);
                        }
                        done_counter.fetch_add(1, Ordering::Relaxed);
                        emit_progress("broad", false);
                    }
                    Ok(())
                })
        });

        let mut st = broad_state.into_inner().unwrap();
        if !st.pending_shards.is_empty() && n_rollout > 0 && !stop_requested() {
            let records = std::mem::take(&mut st.pending_shards);
            let elapsed_now = prior_elapsed_s + t_start.elapsed().as_secs_f64();
            checkpointer.submit(ShardFlushJob {
                shards_path: shards_path.clone(),
                records,
                completed_broad: st.completed,
                completed_hard: rollout_completed,
                total_broad_planned: n_broad,
                total_rollout_planned: n_rollout,
                total_items,
                elapsed_s: elapsed_now,
                phase: "broad",
                logger: Arc::clone(&logger),
            });
        }
        broad_slots = st.slots;
        broad_completed = st.completed;
        upgraded_3ply_cubes = st.upgraded_3ply_cubes;
        broad_res?;
        checkpointer.flush()?;
        if stop_requested() || broad_completed < n_broad {
            interrupted = true;
        }
    }
    let broad_s = t_broad.elapsed().as_secs_f64();
    emit_progress("broad", true);
    eprintln!(
        "labeled {broad_completed}/{n_broad} broad items in {broad_s:.2}s (3ply_cube_upgrades={upgraded_3ply_cubes})"
    );

    // 8. Label hard + rival positions continuously with LPT scheduling (`HardCube` first,
    //    sub-sorted by pip count descending), lockstep micro-batched bulk rollouts,
    //    trial-level splitting on the final `~2 * threads` tail items, and O(delta) shard checkpoints.
    let t_hard = Instant::now();
    let cancel = CancelToken::new();
    let truncate_plies = if args.rollout_truncate == 0 {
        None
    } else {
        Some(args.rollout_truncate)
    };
    let base_ro_cfg = RolloutConfig {
        trials: args.rollout_trials,
        batch_size: args.rollout_trials,
        truncate_plies,
        vr_plies: args.rollout_vr_plies,
        playout_plies: 0,
        stratified: true,
        seed: args.seed,
        threads: 1,
        disable_playout_bearoff: false,
    };

    if !interrupted && rollout_completed < n_rollout {
        let mut hard_schedule: Vec<usize> = (0..n_rollout)
            .filter(|&i| rollout_slots[i].is_none())
            .collect();
        // LPT order: HardCube (2 rollout branches) -> HardContact -> RivalCandidate,
        // sub-sorted by pip count descending so deepest contact rollouts run earliest.
        hard_schedule.sort_by_key(|&abs_idx| {
            let tier = match rollout_items[abs_idx].kind {
                LabelKind::HardCube => 0u8,
                LabelKind::HardContact => 1u8,
                _ => 2u8,
            };
            (
                tier,
                Reverse(estimated_pip_count(&rollout_items[abs_idx].board)),
                abs_idx,
            )
        });

        let tail_len = if args.threads > 1 {
            (2 * args.threads).min(hard_schedule.len())
        } else {
            0
        };
        let bulk_len = hard_schedule.len() - tail_len;
        let (bulk_schedule, tail_schedule) = hard_schedule.split_at(bulk_len);

        if !bulk_schedule.is_empty() {
            struct HardState {
                slots: Vec<Option<Arc<LabeledRow>>>,
                completed: usize,
                pending_shards: Vec<ShardRecord>,
            }

            let hard_state = Mutex::new(HardState {
                slots: rollout_slots,
                completed: rollout_completed,
                pending_shards: Vec::with_capacity(args.checkpoint_every_hard.max(1)),
            });
            let n_hard_workers = args.threads.min(bulk_schedule.len()).max(1);
            let next_sched = AtomicUsize::new(0);
            let hard_res: Result<(), String> = pool.install(|| {
                (0..n_hard_workers)
                    .into_par_iter()
                    .try_for_each(|_| -> Result<(), String> {
                        loop {
                            if stop_requested() {
                                break;
                            }
                            let s_idx = next_sched.fetch_add(1, Ordering::Relaxed);
                            if s_idx >= bulk_schedule.len() {
                                break;
                            }
                            let abs_idx = bulk_schedule[s_idx];
                            let item = &rollout_items[abs_idx];
                            debug_assert!(item.kind.is_rollout());
                            let item_seed = args.seed ^ SplitMix64::mix(abs_idx as u64 + 1);
                            let row = label_rollout_item(
                                &engine,
                                args.mode,
                                item,
                                &base_ro_cfg,
                                args.hard_weight,
                                item_seed,
                                &cancel,
                            )?;
                            let row_arc = Arc::new(row);

                            let ckpt_job = {
                                let mut st = hard_state.lock().unwrap();
                                st.slots[abs_idx] = Some(Arc::clone(&row_arc));
                                st.completed += 1;
                                if args.checkpoint_every_hard > 0 {
                                    st.pending_shards.push(ShardRecord {
                                        is_rollout: true,
                                        abs_idx,
                                        row: row_arc,
                                    });
                                }
                                if args.checkpoint_every_hard > 0
                                    && st.pending_shards.len() >= args.checkpoint_every_hard
                                    && st.completed < n_rollout
                                    && !stop_requested()
                                {
                                    let records = std::mem::take(&mut st.pending_shards);
                                    let elapsed_now =
                                        prior_elapsed_s + t_start.elapsed().as_secs_f64();
                                    Some(ShardFlushJob {
                                        shards_path: shards_path.clone(),
                                        records,
                                        completed_broad: broad_completed,
                                        completed_hard: st.completed,
                                        total_broad_planned: n_broad,
                                        total_rollout_planned: n_rollout,
                                        total_items,
                                        elapsed_s: elapsed_now,
                                        phase: "hard",
                                        logger: Arc::clone(&logger),
                                    })
                                } else {
                                    None
                                }
                            };

                            if let Some(job) = ckpt_job {
                                checkpointer.submit(job);
                            }
                            done_counter.fetch_add(1, Ordering::Relaxed);
                            emit_progress("hard", false);
                        }
                        Ok(())
                    })
            });

            let mut st = hard_state.into_inner().unwrap();
            if !st.pending_shards.is_empty() && !tail_schedule.is_empty() && !stop_requested() {
                let records = std::mem::take(&mut st.pending_shards);
                let elapsed_now = prior_elapsed_s + t_start.elapsed().as_secs_f64();
                checkpointer.submit(ShardFlushJob {
                    shards_path: shards_path.clone(),
                    records,
                    completed_broad: broad_completed,
                    completed_hard: st.completed,
                    total_broad_planned: n_broad,
                    total_rollout_planned: n_rollout,
                    total_items,
                    elapsed_s: elapsed_now,
                    phase: "hard",
                    logger: Arc::clone(&logger),
                });
            }
            rollout_slots = st.slots;
            rollout_completed = st.completed;
            hard_res?;
        }

        // Trial-level split for the final `~2 * threads` tail items (0-ULP ascending reduction,
        // keeping all P+E cores busy right down to the last trial chunk).
        if !stop_requested() && !tail_schedule.is_empty() {
            let tail_rows = label_rollout_tail_trial_split(
                &pool,
                &engine,
                args.mode,
                &rollout_items,
                tail_schedule,
                &base_ro_cfg,
                args.hard_weight,
                args.seed,
                &cancel,
                args.threads,
            )?;
            for (abs_idx, row) in tail_rows {
                rollout_slots[abs_idx] = Some(Arc::new(row));
                rollout_completed += 1;
                done_counter.fetch_add(1, Ordering::Relaxed);
            }
            emit_progress("hard", false);
        }

        if stop_requested() || rollout_completed < n_rollout {
            interrupted = true;
        }
    }
    let hard_s = t_hard.elapsed().as_secs_f64();
    emit_progress("hard", true);

    // Join background checkpointer cleanly before final/interrupt write so no rename races occur.
    checkpointer.finish()?;

    let final_elapsed = prior_elapsed_s + t_start.elapsed().as_secs_f64();
    let (broad_rows, broad_indices) = collect_completed_slots(&broad_slots);
    let (rollout_rows, rollout_indices) = collect_completed_slots(&rollout_slots);

    // 9. Handle graceful interruption -> atomic <out>.partial.npz flush + clean exit.
    if interrupted && (broad_rows.len() < n_broad || rollout_rows.len() < n_rollout) {
        save_bank_npz(
            &partial_path,
            &args,
            &config,
            &model,
            &broad_rows,
            broad_indices.as_deref(),
            &rollout_rows,
            rollout_indices.as_deref(),
            n_broad,
            n_hard,
            n_rivals,
            upgraded_3ply_cubes,
            mined.games_played,
            mine_s,
            broad_s,
            hard_s,
            final_elapsed,
            true,
        )?;
        if shards_path.exists() {
            let _ = fs::remove_file(&shards_path);
        }
        let saved_items = broad_rows.len() + rollout_rows.len();
        logger.emit(
            "checkpoint",
            json!({
                "kind": "interrupt",
                "path": partial_path.display().to_string(),
                "resume_state_path": partial_path.display().to_string(),
                "completed_broad": broad_rows.len(),
                "completed_hard": rollout_rows.len(),
                "items": saved_items,
                "total_items": total_items,
                "elapsed_s": final_elapsed,
            }),
        );
        logger.emit(
            "run_end",
            json!({
                "status": "interrupted",
                "elapsed_s": final_elapsed,
                "items": saved_items,
                "total_items": total_items,
                "completed_broad": broad_rows.len(),
                "completed_hard": rollout_rows.len(),
                "resume_state_path": partial_path.display().to_string(),
                "save_path": args.out.display().to_string(),
            }),
        );
        eprintln!(
            "interrupted cleanly -> saved partial checkpoint {} (broad={}/{n_broad}, hard+rival={}/{n_rollout}) in {final_elapsed:.2}s; re-run with --resume to continue",
            partial_path.display(),
            broad_rows.len(),
            rollout_rows.len()
        );
        return Ok(());
    }

    // 10. Normal completion: atomically write final .npz (100% deterministic original `abs_idx` order)
    //     and remove partial checkpoint.
    debug_assert!(broad_indices.is_none());
    debug_assert!(rollout_indices.is_none());
    let tag_counts = save_bank_npz(
        &args.out,
        &args,
        &config,
        &model,
        &broad_rows,
        None,
        &rollout_rows,
        None,
        n_broad,
        n_hard,
        n_rivals,
        upgraded_3ply_cubes,
        mined.games_played,
        mine_s,
        broad_s,
        hard_s,
        final_elapsed,
        false,
    )?;

    if partial_path.exists() {
        let _ = fs::remove_file(&partial_path);
    }
    if shards_path.exists() {
        let _ = fs::remove_file(&shards_path);
    }

    let total_rows = broad_rows.len() + rollout_rows.len();
    logger.emit(
        "run_end",
        json!({
            "status": "ok",
            "elapsed_s": final_elapsed,
            "items": total_rows,
            "total_items": total_rows,
            "completed_broad": broad_rows.len(),
            "completed_hard": rollout_rows.len(),
            "broad_rows": broad_rows.len(),
            "hard_rows": tag_counts[TAG_HARD_CONTACT as usize] + tag_counts[TAG_HARD_CUBE as usize],
            "rival_rows": tag_counts[TAG_RIVAL_CANDIDATE as usize],
            "upgraded_3ply_cubes": upgraded_3ply_cubes,
            "save_path": args.out.display().to_string(),
        }),
    );

    eprintln!(
        "wrote {} ({total_rows} rows: broad_checker={}, broad_cube={}, hard_contact={}, hard_cube={}, rival={}, sibling_anchor={}) in {final_elapsed:.2}s",
        args.out.display(),
        tag_counts[0],
        tag_counts[1],
        tag_counts[2],
        tag_counts[3],
        tag_counts[4],
        tag_counts[5],
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extreme_gap_is_inclusive_and_tracks_the_side_on_roll() {
        let mut b = BoardState::initial();
        b.points = [0; 24];
        b.points[9] = 15;
        b.points[23] = -11;
        b.off = [0, 4];
        b.turn = WHITE;
        assert_eq!(extreme_stratum(&b), None);
        b.points[23] = -10;
        b.off[1] = 5;
        assert_eq!(extreme_stratum(&b), Some(0));
        b.turn = 1 - WHITE;
        assert_eq!(extreme_stratum(&b), Some(1));
        b.points[9] -= 1;
        b.bar[0] = 1;
        assert_eq!(extreme_stratum(&b), Some(3));
        b.turn = WHITE;
        assert_eq!(extreme_stratum(&b), Some(2));
        b.points.reverse();
        for v in &mut b.points {
            *v = -*v;
        }
        b.bar.reverse();
        b.off.reverse();
        assert_eq!(extreme_stratum(&b), Some(3));
        assert_eq!(extreme_quotas(100), [60, 25, 10, 5]);
        assert_eq!(extreme_quotas(1088).iter().sum::<usize>(), 1088);
    }

    #[test]
    fn blockade_requires_an_opponent_behind_the_window() {
        let mut b = BoardState::initial();
        b.points = [0; 24];
        b.points[6..12].copy_from_slice(&[2, 0, 2, 2, 0, 2]);
        b.points[20] = -1;
        assert!(!has_blockade(&b));
        b.points[4] = -1;
        assert!(has_blockade(&b));
        b.points.reverse();
        b.points.iter_mut().for_each(|p| *p = -*p);
        assert!(has_blockade(&b));
        b.points[19] = 0;
        assert!(!has_blockade(&b));
        b.bar[0] = 1;
        assert!(has_blockade(&b));
        b.points[12] = -1;
        assert!(!has_blockade(&b));
    }

    fn test_cubeful_model_path() -> Option<PathBuf> {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../local-exports/cubeful_money_512_512_256_256.bin");
        p.is_file().then_some(p)
    }

    #[test]
    fn parallel_mine_positions_is_deterministic_and_emits_mine_telemetry() {
        let Some(model_path) = test_cubeful_model_path() else {
            eprintln!("skipping: local-exports/cubeful_money_512_512_256_256.bin not found");
            return;
        };
        let model = Arc::new(Model::load(&model_path).expect("load model"));
        let mut cfg = SearchConfig::default();
        cfg.clamp_cubeful_leaves = true;
        cfg.board_sanity = true;
        cfg.threads = 1;
        cfg.cache_mb = 8;
        let engine =
            Engine::from_model_with_config(model, EngineMode::Cubeful, cfg).expect("build engine");

        let tmp_metrics = env::temp_dir().join(format!(
            "puretd_label_bank_mine_test_{}.jsonl",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp_metrics);

        let pool1 = build_all_core_pool(1).expect("pool 1");
        let pool4 = build_all_core_pool(4).expect("pool 4");

        let logger_noop = MetricsLogger::new(None).expect("noop logger");
        let logger_file = MetricsLogger::new(Some(&tmp_metrics)).expect("file logger");

        let b1 = mine_positions(
            &pool1,
            &engine,
            BankMode::Cubeful,
            64,
            16,
            0.12,
            false,
            false,
            3,
            20261206,
            false,
            Instant::now(),
            &logger_noop,
        )
        .expect("mine 1t");

        let b4 = mine_positions(
            &pool4,
            &engine,
            BankMode::Cubeful,
            64,
            16,
            0.12,
            false,
            false,
            3,
            20261206,
            false,
            Instant::now(),
            &logger_file,
        )
        .expect("mine 4t");

        assert_eq!(b1.broad.len(), 64);
        assert_eq!(b1.hard.len(), 16);
        assert_eq!(b1.games_played, b4.games_played);
        assert_eq!(b1.broad.len(), b4.broad.len());
        assert_eq!(b1.hard.len(), b4.hard.len());
        assert_eq!(b1.rivals.len(), b4.rivals.len());

        let item_key = |it: &MinedItem| {
            (
                make_dedup_key(&it.board, it.cube, it.is_cube_action),
                it.kind.tag(),
            )
        };
        for (a, b) in b1.broad.iter().zip(b4.broad.iter()) {
            assert_eq!(item_key(a), item_key(b), "broad mismatch between 1t and 4t");
        }
        for (a, b) in b1.hard.iter().zip(b4.hard.iter()) {
            assert_eq!(item_key(a), item_key(b), "hard mismatch between 1t and 4t");
        }
        for (a, b) in b1.rivals.iter().zip(b4.rivals.iter()) {
            assert_eq!(item_key(a), item_key(b), "rival mismatch between 1t and 4t");
        }

        // Verify live "mine" progress telemetry was written to metrics.jsonl.
        let text = fs::read_to_string(&tmp_metrics).expect("read metrics");
        let _ = fs::remove_file(&tmp_metrics);
        let events: Vec<Value> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("valid json"))
            .collect();
        assert!(
            events.len() >= 2,
            "expected at least start & end mine progress events, got {}",
            events.len()
        );
        let last = events.last().unwrap();
        assert_eq!(last.get("event").and_then(Value::as_str), Some("progress"));
        assert_eq!(last.get("phase").and_then(Value::as_str), Some("mine"));
        assert_eq!(last.get("items").and_then(Value::as_u64), Some(80));
        assert_eq!(last.get("total_items").and_then(Value::as_u64), Some(80));
        assert_eq!(last.get("mined_broad").and_then(Value::as_u64), Some(64));
        assert_eq!(last.get("mined_hard").and_then(Value::as_u64), Some(16));
        assert!(
            last.get("games_played")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                > 0
        );
    }

    #[test]
    fn fast_crc32_matches_scalar_reference_across_lengths_and_alignments() {
        let crc32_ref = |data: &[u8]| -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
                crc = CRC32_TABLES[0][idx] ^ (crc >> 8);
            }
            !crc
        };

        // Standard IEEE 802.3 test vector ("123456789" -> 0xCBF43926).
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_slice_by_8(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(&[]), 0x0000_0000);

        let mut buf = vec![0u8; 65_551];
        let mut rng = SplitMix64::new(0xC0DE_CAFE_1234_5678);
        for b in &mut buf {
            *b = (rng.next_u64() & 0xFF) as u8;
        }

        // Check every length 0..=129 across unaligned offsets 0..8.
        for off in 0..8usize {
            for len in 0..=129usize {
                let slice = &buf[off..off + len];
                let expected = crc32_ref(slice);
                assert_eq!(
                    crc32_slice_by_8(slice),
                    expected,
                    "slice8 mismatch off={off} len={len}"
                );
                assert_eq!(crc32(slice), expected, "crc32 mismatch off={off} len={len}");
            }
        }
        // Check large buffer.
        let large_expected = crc32_ref(&buf);
        assert_eq!(crc32_slice_by_8(&buf), large_expected);
        assert_eq!(crc32(&buf), large_expected);
    }

    #[test]
    fn npy_f32_bulk_roundtrip_and_sparse_partial_resume() {
        // 1) Bulk little-endian f32 NPY encode/decode round-trip (bit-exact).
        let vals: Vec<f32> = (0..1024).map(|i| (i as f32) * 0.125 - 42.5).collect();
        let encoded = make_npy_f32(&[32, 32], &vals);
        let (shape, decoded) = decode_npy_f32(&encoded).expect("decode f32 npy");
        assert_eq!(shape, vec![32, 32]);
        for (a, b) in vals.iter().zip(decoded.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // 2) Sparse LPT partial checkpoint save & resume round-trip.
        let Some(model_path) = test_cubeful_model_path() else {
            return;
        };
        let model = Arc::new(Model::load(&model_path).expect("load model"));
        let tmp_npz = env::temp_dir().join(format!(
            "puretd_label_bank_sparse_resume_{}.partial.npz",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp_npz);

        let args = CliArgs {
            model: model_path,
            bearoff: None,
            bearoff_explicit: false,
            mode: BankMode::Cubeful,
            broad_positions: 6,
            hard_positions: 4,
            hard_weight: 3.0,
            rollout_trials: 36,
            rollout_truncate: 12,
            rollout_vr_plies: 6,
            explore_prob: 0.12,
            trapped_contact: false,
            extreme_contact: false,
            pre_bearoff: false,
            include_siblings: false,
            sibling_top_k: 3,
            threads: 2,
            seed: 4242,
            out: tmp_npz.clone(),
            metrics_log: None,
            resume: true,
            checkpoint_every_broad: 2,
            checkpoint_every_hard: 2,
            raw_argv: vec![],
        };

        let make_row = |v: f32, tag: u8| {
            let mut x = [0.0f32; MAX_FEAT_DIM];
            for slot in x.iter_mut().take(args.mode.feature_dim()) {
                *slot = v;
            }
            Arc::new(LabeledRow {
                x,
                tgt_scalar: v,
                tgt_prob5: [0.0; 5],
                w: if tag >= 2 { 3.0 } else { 1.0 },
                tag,
                upgraded_3ply_cube: false,
            })
        };

        // Simulate sparse LPT completion: broad slots {1, 4} and hard slots {0, 3}.
        let mut broad_slots: Vec<Option<Arc<LabeledRow>>> = vec![None; 6];
        broad_slots[1] = Some(make_row(0.25, TAG_BROAD_CUBE));
        broad_slots[4] = Some(make_row(-0.5, TAG_BROAD_CHECKER));
        let mut hard_slots: Vec<Option<Arc<LabeledRow>>> = vec![None; 4];
        hard_slots[0] = Some(make_row(0.75, TAG_HARD_CUBE));
        hard_slots[3] = Some(make_row(-0.125, TAG_RIVAL_CANDIDATE));

        let (b_rows, b_idxs) = collect_completed_slots(&broad_slots);
        let (h_rows, h_idxs) = collect_completed_slots(&hard_slots);
        assert_eq!(b_idxs, Some(vec![1, 4]));
        assert_eq!(h_idxs, Some(vec![0, 3]));

        let config = CheckpointConfig::new(&args).unwrap();
        save_bank_npz(
            &tmp_npz,
            &args,
            &config,
            &model,
            &b_rows,
            b_idxs.as_deref(),
            &h_rows,
            h_idxs.as_deref(),
            6,
            2,
            2,
            1,
            10,
            0.1,
            0.2,
            0.3,
            0.6,
            true,
        )
        .expect("save sparse partial");

        let resumed = load_partial_resume(&tmp_npz, &config, 6, 4).expect("load sparse partial");
        let _ = fs::remove_file(&tmp_npz);

        assert_eq!(resumed.completed_broad, 2);
        assert_eq!(resumed.completed_hard, 2);
        assert!(resumed.broad_slots[0].is_none());
        assert_eq!(resumed.broad_slots[1].as_ref().unwrap().tgt_scalar, 0.25);
        assert!(resumed.broad_slots[2].is_none());
        assert!(resumed.broad_slots[3].is_none());
        assert_eq!(resumed.broad_slots[4].as_ref().unwrap().tgt_scalar, -0.5);
        assert!(resumed.broad_slots[5].is_none());
        assert_eq!(resumed.rollout_slots[0].as_ref().unwrap().tgt_scalar, 0.75);
        assert!(resumed.rollout_slots[1].is_none());
        assert!(resumed.rollout_slots[2].is_none());
        assert_eq!(
            resumed.rollout_slots[3].as_ref().unwrap().tgt_scalar,
            -0.125
        );

        // 3) Append-only shard journal replay + truncated-tail crash tolerance.
        let tmp_shards = env::temp_dir().join(format!(
            "puretd_label_bank_shards_test_{}.partial.shards",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp_shards);
        let rec1 = vec![
            ShardRecord {
                is_rollout: false,
                abs_idx: 2,
                row: make_row(0.5, TAG_BROAD_CHECKER),
            },
            ShardRecord {
                is_rollout: true,
                abs_idx: 1,
                row: make_row(-0.25, TAG_HARD_CONTACT),
            },
        ];
        append_checkpoint_shard(&tmp_shards, &config, &rec1).expect("append shard 1");
        // Simulate abrupt crash leaving trailing garbage bytes.
        {
            let mut f = OpenOptions::new().append(true).open(&tmp_shards).unwrap();
            f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02]).unwrap();
        }
        let mut b_slots = resumed.broad_slots;
        let mut r_slots = resumed.rollout_slots;
        let mut b_done = resumed.completed_broad;
        let mut r_done = resumed.completed_hard;
        let mut upg = resumed.prior_upgraded_3ply_cubes;
        let replayed = replay_checkpoint_shards(
            &tmp_shards,
            &config,
            &mut b_slots,
            &mut r_slots,
            &mut b_done,
            &mut r_done,
            &mut upg,
        )
        .expect("replay shards with truncated tail");
        let _ = fs::remove_file(&tmp_shards);
        assert_eq!(replayed, 2);
        assert_eq!(b_done, 3);
        assert_eq!(r_done, 3);
        assert_eq!(b_slots[2].as_ref().unwrap().tgt_scalar, 0.5);
        assert_eq!(r_slots[1].as_ref().unwrap().tgt_scalar, -0.25);
    }

    #[test]
    fn tail_trial_split_matches_single_thread_zero_ulp() {
        let Some(model_path) = test_cubeful_model_path() else {
            return;
        };
        let model = Arc::new(Model::load(&model_path).expect("load model"));
        let mut cfg = SearchConfig::default_for_mode(EngineMode::Cubeful);
        cfg.clamp_cubeful_leaves = true;
        cfg.board_sanity = true;
        cfg.threads = 1;
        cfg.cache_mb = 0;
        cfg.cache_stats = false;
        let engine =
            Engine::from_model_with_config(model, EngineMode::Cubeful, cfg).expect("build engine");

        let board = BoardState::initial();
        let cube = CubeState::centered(true);
        let items = vec![
            MinedItem {
                board,
                cube: Some(cube),
                kind: LabelKind::HardCube,
                is_cube_action: true,
                weight: 1.0,
            },
            MinedItem {
                board,
                cube: Some(cube),
                kind: LabelKind::HardContact,
                is_cube_action: false,
                weight: 1.0,
            },
        ];
        let ro_cfg = RolloutConfig {
            trials: 12,
            batch_size: 12,
            truncate_plies: Some(6),
            vr_plies: 2,
            playout_plies: 0,
            stratified: true,
            seed: 999,
            threads: 1,
            disable_playout_bearoff: false,
        };
        let cancel = CancelToken::new();
        let pool = build_all_core_pool(4).expect("pool 4");
        let tail = label_rollout_tail_trial_split(
            &pool,
            &engine,
            BankMode::Cubeful,
            &items,
            &[0, 1],
            &ro_cfg,
            3.0,
            999,
            &cancel,
            4,
        )
        .expect("tail trial split");
        assert_eq!(tail.len(), 2);

        for (abs_idx, got) in tail {
            let item_seed = 999 ^ SplitMix64::mix(abs_idx as u64 + 1);
            let exp = label_rollout_item(
                &engine,
                BankMode::Cubeful,
                &items[abs_idx],
                &ro_cfg,
                3.0,
                item_seed,
                &cancel,
            )
            .expect("single-thread rollout");
            assert_eq!(
                got.tgt_scalar.to_bits(),
                exp.tgt_scalar.to_bits(),
                "0-ULP mismatch on tail item {abs_idx}"
            );
            assert_eq!(got.w.to_bits(), exp.w.to_bits());
            assert_eq!(got.tag, exp.tag);
        }
    }

    // Exercise the same entry point as the CLI, without installing process-wide signal handlers.
    fn check_resume(shards: bool) {
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../local-exports/cubeless_prob5_512_512_256_256.bin");
        if !model_path.is_file() {
            eprintln!("skipping: export the default Prob5 model first");
            return;
        }
        let path =
            env::temp_dir().join(format!("puretd-resume-{}-{shards}.npz", std::process::id()));
        let args = parse_argv(
            [
                "label_bank",
                "--model",
                model_path.to_str().unwrap(),
                "--mode",
                "prob5",
                "--bearoff",
                "none",
                "--seed",
                "20261213",
                "--include-siblings",
                "--sibling-top-k",
                "3",
                "--broad-positions",
                "3",
                "--hard-positions",
                "0",
                "--threads",
                "1",
                "--resume",
                "--out",
                path.to_str().unwrap(),
            ]
            .map(String::from)
            .to_vec(),
        )
        .unwrap();
        let partial = if shards {
            partial_shards_path(&path)
        } else {
            partial_npz_path(&path)
        };
        let _ = fs::remove_file(&partial);
        let config = CheckpointConfig::new(&args).unwrap();
        // Use one real position from an uninterrupted reference bank. Final banks
        // have the same row and metadata layout as the legacy (pre-config) NPZ.
        run_with_args(args.clone()).expect("uninterrupted bank");
        let reference = read_uncompressed_npz(&path).unwrap();
        let meta = decode_npy_meta_json(&reference["meta.npy"]).unwrap();
        let total = meta["planned_broad"].as_u64().unwrap() as usize;
        // Legacy NPZ files identify the teacher by path only.
        let mut other_teacher = args.clone();
        other_teacher.model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../local-exports/cubeful_money_512_512_256_256.bin");
        if other_teacher.model.exists() {
            let other = CheckpointConfig::new(&other_teacher).unwrap();
            assert!(load_partial_resume(&path, &other, total, 0).is_err());
        }
        let mut baseline = load_partial_resume(&path, &config, total, 0).unwrap();
        let row = baseline.broad_slots[0].take().unwrap();
        fs::remove_file(&path).unwrap();
        if shards {
            append_checkpoint_shard(
                &partial,
                &config,
                &[ShardRecord {
                    is_rollout: false,
                    abs_idx: 0,
                    row,
                }],
            )
            .unwrap();
        } else {
            let model = Model::load(&model_path).unwrap();
            save_bank_npz(
                &partial,
                &args,
                &config,
                &model,
                &[row],
                None,
                &[],
                None,
                total,
                0,
                0,
                0,
                1,
                0.,
                0.,
                0.,
                0.,
                true,
            )
            .unwrap();
        }
        let before = fs::read(&partial).unwrap();
        for changed in [
            CliArgs {
                sibling_top_k: 1,
                ..args.clone()
            },
            CliArgs {
                include_siblings: false,
                ..args.clone()
            },
            CliArgs {
                trapped_contact: true,
                pre_bearoff: true,
                broad_positions: 0,
                hard_positions: 2,
                include_siblings: false,
                ..args.clone()
            },
            CliArgs {
                trapped_contact: true,
                extreme_contact: true,
                ..args.clone()
            },
            CliArgs {
                trapped_contact: true,
                ..args.clone()
            },
            CliArgs {
                explore_prob: 0.0,
                ..args.clone()
            },
            CliArgs {
                broad_positions: 5,
                ..args.clone()
            },
            CliArgs {
                seed: 0,
                ..args.clone()
            },
            CliArgs {
                rollout_trials: 1,
                ..args.clone()
            },
        ] {
            let result = run_with_args(changed);
            let err = result.expect_err("accepted an incompatible checkpoint");
            assert!(err.contains("incompatible checkpoint ("), "{err}");
            assert_eq!(fs::read(&partial).unwrap(), before);
            assert!(!path.exists());
        }
        if shards {
            // Version 1 had no mining settings. Its payload and CRC format match v2.
            let payload_start = 16 + read_u32_le(&before, 12).unwrap() as usize;
            let mut legacy = SHARD_MAGIC.to_vec();
            legacy.extend_from_slice(&1u32.to_le_bytes());
            legacy.extend_from_slice(&[1, 0, 0, 0]);
            legacy.extend_from_slice(&args.seed.to_le_bytes());
            legacy.extend_from_slice(&196u32.to_le_bytes());
            legacy.extend_from_slice(&before[payload_start..]);
            fs::write(&partial, &legacy).unwrap();
            let err = run_with_args(CliArgs {
                sibling_top_k: 1,
                ..args.clone()
            })
            .unwrap_err();
            assert!(err.contains("incompatible checkpoint row"), "{err}");
            assert_eq!(fs::read(&partial).unwrap(), legacy);
        }
        run_with_args(CliArgs {
            threads: 2,
            checkpoint_every_broad: 1,
            ..args
        })
        .expect("resume with different worker count and checkpoint cadence");
        let resumed = read_uncompressed_npz(&path).unwrap();
        fs::remove_file(path).unwrap();
        assert!(!partial.exists());
        for key in ["x.npy", "tgt.npy", "tag.npy", "w.npy"] {
            assert_eq!(resumed[key], reference[key], "{key} differs after resume");
        }
    }

    #[test]
    fn checkpoint_detects_replaced_teacher_and_bearoff_at_same_paths() {
        let prefix = env::temp_dir().join(format!("puretd-input-{}", std::process::id()));
        let teacher = prefix.with_extension("teacher");
        let bearoff = prefix.with_extension("bearoff");
        fs::write(&teacher, b"teacher 1").unwrap();
        fs::write(&bearoff, b"bearoff 1").unwrap();
        let args = parse_argv(vec![
            "label_bank".into(),
            "--model".into(),
            teacher.display().to_string(),
            "--bearoff".into(),
            bearoff.display().to_string(),
            "--mode".into(),
            "prob5".into(),
            "--out".into(),
            "bank.npz".into(),
        ])
        .unwrap();
        let config = CheckpointConfig::new(&args).unwrap();
        fs::write(&teacher, b"teacher 2").unwrap();
        let changed = CheckpointConfig::new(&args).unwrap();
        assert!(config
            .validate(json!(changed))
            .unwrap_err()
            .contains("teacher_crc32"));
        fs::write(&bearoff, b"bearoff 2").unwrap();
        let changed_again = CheckpointConfig::new(&args).unwrap();
        assert!(changed
            .validate(json!(changed_again))
            .unwrap_err()
            .contains("bearoff_crc32"));
        fs::remove_file(teacher).unwrap();
        fs::remove_file(bearoff).unwrap();
    }

    #[test]
    fn partial_npz_checks_config_and_resumes_bit_exactly() {
        check_resume(false);
    }

    #[test]
    fn shard_journal_checks_config_and_resumes_legacy_rows_bit_exactly() {
        check_resume(true);
    }

    #[test]
    fn trapped_contacts_keep_two_choices_and_preserve_order_across_threads() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../local-exports/cubeless_prob5_512_512_256_256.bin");
        if !path.is_file() {
            eprintln!("skipping: export the default Prob5 model first");
            return;
        }
        let engine = Engine::from_model(Arc::new(Model::load(&path).unwrap()), EngineMode::Prob5)
            .unwrap()
            .with_threads(1);
        let mine = |threads| {
            mine_positions(
                &build_all_core_pool(threads).unwrap(),
                &engine,
                BankMode::Prob5,
                0,
                12,
                0.12,
                true,
                false,
                3,
                20261215,
                false,
                Instant::now(),
                &MetricsLogger::new(None).unwrap(),
            )
            .unwrap()
        };
        let single = mine(1);
        let parallel = mine(4);
        assert!(single.broad.is_empty());
        assert_eq!(single.hard.len(), 12);
        assert_eq!(single.rivals.len(), 24);
        assert!(single.games_played >= single.hard.len());
        assert!(single.hard.iter().all(|item| has_blockade(&item.board)));
        let keys = |bank: &MinedBank| {
            bank.hard
                .iter()
                .chain(&bank.rivals)
                .map(|r| CacheKey::pack_board(&r.board))
                .collect::<Vec<_>>()
        };
        assert_eq!(keys(&single), keys(&parallel));
        assert_eq!(keys(&single).into_iter().collect::<HashSet<_>>().len(), 36);
        for (root, choices) in single.hard.iter().zip(single.rivals.chunks_exact(2)) {
            assert!(choices
                .iter()
                .all(|r| r.board.turn != root.board.turn && !r.board.is_game_over()));
        }
    }

    #[test]
    fn include_siblings_mines_and_labels_prob5_deterministically() {
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../local-exports/cubeless_prob5_512_512_256_256.bin");
        if !model_path.exists() {
            eprintln!("skipping: local-exports/cubeless_prob5_512_512_256_256.bin not found");
            return;
        }
        let model = Arc::new(Model::load(&model_path).expect("load prob5 model"));
        let mut cfg = SearchConfig::default_for_mode(EngineMode::Prob5);
        cfg.board_sanity = true;
        cfg.threads = 1;
        cfg.cache_mb = 4;
        let engine =
            Engine::from_model_with_config(model, EngineMode::Prob5, cfg).expect("build engine");
        let pool1 = build_all_core_pool(1).expect("pool 1");
        let pool4 = build_all_core_pool(4).expect("pool 4");
        let logger = MetricsLogger::new(None).expect("noop logger");

        let b1 = mine_positions(
            &pool1,
            &engine,
            BankMode::Prob5,
            24,
            0,
            0.12,
            false,
            true,
            3,
            20261213,
            false,
            Instant::now(),
            &logger,
        )
        .expect("mine siblings 1t");
        let b4 = mine_positions(
            &pool4,
            &engine,
            BankMode::Prob5,
            24,
            0,
            0.12,
            false,
            true,
            3,
            20261213,
            false,
            Instant::now(),
            &logger,
        )
        .expect("mine siblings 4t");

        assert_eq!(b1.broad.len(), b4.broad.len());
        let n_2ply = b1
            .broad
            .iter()
            .filter(|it| matches!(it.kind, LabelKind::BroadChecker))
            .count();
        let n_anc = b1
            .broad
            .iter()
            .filter(|it| matches!(it.kind, LabelKind::SiblingAnchor))
            .count();
        assert_eq!(n_2ply, 24);
        assert!(n_anc > 0, "expected sibling anchor rows");

        let mut scratch = engine.new_scratch();
        for item in b1.broad.iter().take(12) {
            let row =
                label_broad_item(&engine, BankMode::Prob5, item, &mut scratch).expect("label item");
            assert_eq!(row.w.to_bits(), item.weight.to_bits());
            assert_eq!(row.tag, item.kind.tag());
            assert!(row.w > 0.0 && row.w <= 1.0);
        }
    }
}
