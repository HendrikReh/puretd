//! Native 14-core Apple Silicon Rust Expert Iteration (ExIt) Position Miner & Labeler.
//!
//! Mines diverse self-play positions (broad checker/cube + hard contact/backgame/borderline-cube
//! + up to 2 rival top-candidate boards) using a BGNV v2 teacher model, labels them in parallel
//! with:
//! - Broad positions: 2-ply expectimax `W(s,c,2)` / `V(s,c,2)` (upgraded to `Analysis3PlyCube`
//!   on borderline cube decisions where `|v_dt - v_nd| < 0.15` or `|v_dt - 1.0| < 0.15`), or
//!   `value_2ply_prob5` for `prob5` models.
//! - Hard + rival positions: truncated cubeful variance-reduced rollouts (`rollout_position` /
//!   `rollout_cube`), weighted by `--hard-weight`.
//!
//! Supports bulletproof interruption & resume (`SIGINT`/`SIGTERM` graceful flush to
//! `<out>.partial.npz`, periodic checkpoints via `--checkpoint-every`, and exact resume via
//! `--resume`). Writes a standard uncompressed `.npz` archive (ZIP STORE + NumPy NPY v1.0,
//! zero extra crates) containing `x.npy`, `tgt.npy`, `w.npy`, `tag.npy`, and `meta.npy`, plus
//! optional structured JSONL telemetry (`--metrics-log` or `BG_METRICS_LOG`).

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use puretd_nn::{EngineKind, Model, BASE_FEATURES_196};
use puretd_search::leaves::clamp_cubeful_leaf;
use puretd_search::{
    build_all_core_pool, fold_money_cube, AnalysisPreset, BearoffLookup, BearoffStore, CacheKey,
    CancelToken, CubeState, Engine, EngineMode, MoveFilter, RolloutConfig, SearchConfig,
    SearchScratch,
};
use puretd_sys::{encode_state, BoardState, NUM_FEATURES_196, WHITE};
use rayon::prelude::*;
use serde_json::{json, Value};

const TAG_BROAD_CHECKER: u8 = 0;
const TAG_BROAD_CUBE: u8 = 1;
const TAG_HARD_CONTACT: u8 = 2;
const TAG_HARD_CUBE: u8 = 3;
const TAG_RIVAL_CANDIDATE: u8 = 4;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    threads: usize,
    seed: u64,
    out: PathBuf,
    metrics_log: Option<PathBuf>,
    resume: bool,
    checkpoint_every_broad: usize,
    checkpoint_every_hard: usize,
    raw_argv: Vec<String>,
}

fn partial_npz_path(out: &Path) -> PathBuf {
    let mut os = out.as_os_str().to_os_string();
    os.push(".partial.npz");
    PathBuf::from(os)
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
           --threads N              Worker threads (default: 14)\n\
           --seed U64               Deterministic seed (default: 20261206)\n\
           --out PATH               Output uncompressed .npz path\n\
           --metrics-log PATH       Optional JSONL telemetry log path (or BG_METRICS_LOG env)\n\
           --resume                 Resume from <out>.partial.npz if present\n\
           --checkpoint-every N     Save <out>.partial.npz every N items (default: 500 broad / 25 hard; 0 = interrupt-only)"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let raw_argv: Vec<String> = env::args().collect();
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
    if broad_positions == 0 && hard_positions == 0 {
        return Err("at least one of --broad-positions or --hard-positions must be > 0".to_string());
    }

    let checkpoint_every_broad =
        checkpoint_every_override.unwrap_or(DEFAULT_CHECKPOINT_EVERY_BROAD);
    let checkpoint_every_hard =
        checkpoint_every_override.unwrap_or(DEFAULT_CHECKPOINT_EVERY_HARD);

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

fn encode_item_features(
    board: &BoardState,
    cube: Option<CubeState>,
    is_cube_action: bool,
    mode: BankMode,
) -> Vec<f32> {
    let mut feat196 = [0.0f32; NUM_FEATURES_196];
    encode_state(board, &mut feat196);
    match mode {
        BankMode::Prob5 => feat196.to_vec(),
        BankMode::Cubeful => {
            let c = cube.expect("cubeful item must carry cube state");
            let mut out = vec![0.0f32; BASE_FEATURES_196 + 4];
            out[..BASE_FEATURES_196].copy_from_slice(&feat196);
            let persp = c.persp_for(board.turn) as usize;
            out[BASE_FEATURES_196 + persp] = 1.0;
            out[BASE_FEATURES_196 + 3] = if is_cube_action { 1.0 } else { 0.0 };
            out
        }
    }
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
}

fn mine_positions(
    engine_0ply: &Engine,
    mode: BankMode,
    broad_target: usize,
    hard_target: usize,
    explore_prob: f64,
    seed: u64,
) -> Result<MinedBank, String> {
    let mut rng = SplitMix64::new(seed ^ 0x4D49_4E45_5F53_4545);
    let mut scratch = engine_0ply.new_scratch();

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

    let max_games = (broad_target + hard_target).max(64) * 50;
    let relax_after_games = (broad_target + hard_target).max(32) * 15;
    let mut games_played = 0usize;

    while (broad.len() < broad_target || hard.len() < hard_target) && games_played < max_games {
        games_played += 1;
        let relaxed = games_played > relax_after_games;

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

        let mut broad_this_game = 0usize;
        let mut hard_this_game = 0usize;
        let max_broad_per_game = 10usize;
        let max_hard_per_game = 4usize;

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
                    if let Ok(ev) = engine_0ply.analyze_cube(&board, c, 0, &mut scratch) {
                        let borderline = (ev.v_double_take - ev.v_no_double).abs()
                            < BORDERLINE_CUBE_MINE_MARGIN
                            || (ev.v_double_take - 1.0).abs() < BORDERLINE_CUBE_MINE_MARGIN;

                        let need_hard_cube = hard.len() < hard_target
                            && (hard_cube_count < hard_cube_target || relaxed);
                        let need_broad_cube = broad.len() < broad_target
                            && (broad_cube_count < broad_cube_target || relaxed);

                        if borderline && need_hard_cube && hard_this_game < max_hard_per_game {
                            let key = make_dedup_key(&board, Some(c), true);
                            if seen.insert(key) {
                                hard.push(MinedItem {
                                    board,
                                    cube: Some(c),
                                    kind: LabelKind::HardCube,
                                    is_cube_action: true,
                                });
                                hard_cube_count += 1;
                                hard_this_game += 1;
                            }
                        } else if need_broad_cube
                            && broad_this_game < max_broad_per_game
                            && rng.next_f64() < 0.25
                        {
                            let key = make_dedup_key(&board, Some(c), true);
                            if seen.insert(key) {
                                broad.push(MinedItem {
                                    board,
                                    cube: Some(c),
                                    kind: LabelKind::BroadCube,
                                    is_cube_action: true,
                                });
                                broad_cube_count += 1;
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
                .analyze_moves(&board, (d1, d2), cube, 0, &mut scratch)
                .map_err(|e| format!("self-play analyze_moves failed: {e}"))?;

            if moves.is_empty() {
                board.switch_turn();
                continue;
            }

            // Classify difficulty & collect checker-phase positions.
            let (has_contact, is_backgame, is_hard_board) = classify_board_difficulty(&board);
            let close_decision =
                moves.len() >= 2 && (moves[0].score - moves[1].score).abs() < 0.06;
            let is_hard_contact = has_contact
                && (is_backgame || (is_hard_board && close_decision) || (relaxed && close_decision));

            let need_hard_contact = hard.len() < hard_target
                && (hard_contact_count < hard_contact_target || relaxed);
            let need_broad_checker = broad.len() < broad_target
                && (broad_checker_count < broad_checker_target || relaxed);

            if ply >= 2 && is_hard_contact && need_hard_contact && hard_this_game < max_hard_per_game
            {
                let key = make_dedup_key(&board, cube, false);
                if seen.insert(key) {
                    hard.push(MinedItem {
                        board,
                        cube,
                        kind: LabelKind::HardContact,
                        is_cube_action: false,
                    });
                    hard_contact_count += 1;
                    hard_this_game += 1;

                    // Attach up to 2 rival top-candidate resulting boards.
                    let mut added_rivals = 0usize;
                    for m in moves.iter().skip(1) {
                        if added_rivals >= 2 {
                            break;
                        }
                        let rstate = m.play.resulting_state;
                        if rstate.is_game_over() {
                            continue;
                        }
                        let r_is_cube_action = cube.is_some_and(|c| c.can_offer(rstate.turn));
                        let rkey = make_dedup_key(&rstate, cube, r_is_cube_action);
                        if seen.insert(rkey) {
                            rivals.push(MinedItem {
                                board: rstate,
                                cube,
                                kind: LabelKind::RivalCandidate,
                                is_cube_action: r_is_cube_action,
                            });
                            added_rivals += 1;
                        }
                    }
                }
            } else if ply >= 1
                && need_broad_checker
                && broad_this_game < max_broad_per_game
                && rng.next_f64() < 0.25
            {
                let key = make_dedup_key(&board, cube, false);
                if seen.insert(key) {
                    broad.push(MinedItem {
                        board,
                        cube,
                        kind: LabelKind::BroadChecker,
                        is_cube_action: false,
                    });
                    broad_checker_count += 1;
                    broad_this_game += 1;
                }
            }

            // Mild root exploration: with probability `explore_prob`, sample uniformly among
            // top-3 legal moves within `0.10` equity of best.
            let chosen_idx =
                if explore_prob > 0.0 && moves.len() > 1 && rng.next_f64() < explore_prob {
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
    }

    Ok(MinedBank {
        broad,
        hard,
        rivals,
        games_played,
    })
}

// ============================================================================
// Labeling (Broad 2-Ply / 3-Ply-Cube + Hard/Rival Truncated VR Rollouts)
// ============================================================================

#[derive(Clone)]
struct LabeledRow {
    x: Vec<f32>,
    tgt_scalar: f32,
    tgt_prob5: [f32; 5],
    w: f32,
    tag: u8,
    upgraded_3ply_cube: bool,
}

fn label_broad_item(
    engine: &Engine,
    mode: BankMode,
    item: &MinedItem,
    scratch: &mut SearchScratch,
) -> Result<LabeledRow, String> {
    let x = encode_item_features(&item.board, item.cube, item.is_cube_action, mode);
    match (mode, item.kind) {
        (BankMode::Cubeful, LabelKind::BroadChecker) => {
            let c = item.cube.expect("cubeful broad checker needs cube");
            let raw = engine
                .eval_post_cube(&item.board, Some(c), 2, scratch)
                .map_err(|e| format!("broad 2-ply eval_post_cube failed: {e}"))?;
            let val = clamp_cubeful_leaf(raw, &x[..NUM_FEATURES_196], c.gammons_count());
            Ok(LabeledRow {
                x,
                tgt_scalar: val as f32,
                tgt_prob5: [0.0; 5],
                w: 1.0,
                tag: item.kind.tag(),
                upgraded_3ply_cube: false,
            })
        }
        (BankMode::Cubeful, LabelKind::BroadCube) => {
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
            let val = clamp_cubeful_leaf(folded, &x[..NUM_FEATURES_196], c.gammons_count());
            Ok(LabeledRow {
                x,
                tgt_scalar: val as f32,
                tgt_prob5: [0.0; 5],
                w: 1.0,
                tag: item.kind.tag(),
                upgraded_3ply_cube: upgraded,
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
                tgt_prob5: [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32, c[4] as f32],
                w: 1.0,
                tag: item.kind.tag(),
                upgraded_3ply_cube: false,
            })
        }
        other => Err(format!("unexpected broad item kind {other:?}")),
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
    let x = encode_item_features(&item.board, item.cube, item.is_cube_action, mode);
    let mut ro_cfg = *base_ro_cfg;
    ro_cfg.seed = item_seed;

    match (mode, item.kind) {
        (BankMode::Cubeful, LabelKind::HardCube) => {
            let c = item.cube.expect("hard cube needs cube");
            let res = engine
                .rollout_cube(&item.board, c, &ro_cfg, cancel, |_| {})
                .map_err(|e| format!("rollout_cube failed: {e}"))?;
            let persp = c.persp_for(item.board.turn);
            let folded = fold_money_cube(
                res.no_double.mean,
                res.double_take.mean,
                persp,
                c.jacoby,
                true,
            );
            let val = clamp_cubeful_leaf(folded, &x[..NUM_FEATURES_196], c.gammons_count());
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
            let val = clamp_cubeful_leaf(stats.mean, &x[..NUM_FEATURES_196], c.gammons_count());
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
            let (_, _, stats) = engine
                .rollout_position(&item.board, None, false, &ro_cfg, cancel, |_, _| {})
                .map_err(|e| format!("prob5 rollout_position failed: {e}"))?;
            let c = clamp_prob5_f64(stats.probs5_mean);
            Ok(LabeledRow {
                x,
                tgt_scalar: 0.0,
                tgt_prob5: [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32, c[4] as f32],
                w: hard_weight,
                tag: item.kind.tag(),
                upgraded_3ply_cube: false,
            })
        }
        other => Err(format!("unexpected rollout item kind {other:?}")),
    }
}

// ============================================================================
// Pure-Rust Uncompressed .npz Writer & Reader (ZIP STORE + NumPy NPY v1.0)
// ============================================================================

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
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
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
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
    let mut header = format!(
        "{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
    )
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

fn make_npy_f32(shape: &[usize], data: &[f32]) -> Vec<u8> {
    let expected: usize = shape.iter().product();
    assert_eq!(data.len(), expected);
    let mut buf = build_npy_header("<f4", shape);
    buf.reserve(data.len() * 4);
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

fn make_npy_u8(shape: &[usize], data: &[u8]) -> Vec<u8> {
    let expected: usize = shape.iter().product();
    assert_eq!(data.len(), expected);
    let mut buf = build_npy_header("|u1", shape);
    buf.extend_from_slice(data);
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

fn write_uncompressed_npz(path: &Path, entries: &[(&str, &[u8])]) -> Result<(), String> {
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
    let mut w = BufWriter::new(file);

    struct CdEntry<'a> {
        name: &'a str,
        crc: u32,
        size: u32,
        local_off: u32,
    }

    let mut cd_entries: Vec<CdEntry<'_>> = Vec::with_capacity(entries.len());
    let mut offset: u64 = 0;

    for &(name, data) in entries {
        let size = u32::try_from(data.len())
            .map_err(|_| format!("entry '{name}' exceeds 4 GiB standard ZIP limit"))?;
        let local_off = u32::try_from(offset)
            .map_err(|_| "archive offset exceeds 4 GiB standard ZIP limit".to_string())?;
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| format!("entry name '{name}' too long"))?;
        let crc = crc32(data);

        // Local file header (30 bytes + name)
        w.write_all(&0x0403_4B50u32.to_le_bytes())
            .and_then(|_| w.write_all(&20u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes())) // method 0 = STORE
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&crc.to_le_bytes()))
            .and_then(|_| w.write_all(&size.to_le_bytes()))
            .and_then(|_| w.write_all(&size.to_le_bytes()))
            .and_then(|_| w.write_all(&name_len.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(name_bytes))
            .and_then(|_| w.write_all(data))
            .map_err(|e| format!("write zip entry '{name}': {e}"))?;

        offset += 30 + (name_bytes.len() as u64) + (data.len() as u64);
        cd_entries.push(CdEntry {
            name,
            crc,
            size,
            local_off,
        });
    }

    let cd_offset = u32::try_from(offset)
        .map_err(|_| "central directory offset exceeds 4 GiB standard ZIP limit".to_string())?;
    let mut cd_size: u64 = 0;

    for e in &cd_entries {
        let name_bytes = e.name.as_bytes();
        let name_len = name_bytes.len() as u16;
        // Central directory header (46 bytes + name)
        w.write_all(&0x0201_4B50u32.to_le_bytes())
            .and_then(|_| w.write_all(&20u16.to_le_bytes()))
            .and_then(|_| w.write_all(&20u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes()))
            .and_then(|_| w.write_all(&0u16.to_le_bytes())) // method STORE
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
    let n_entries = u16::try_from(cd_entries.len())
        .map_err(|_| "too many zip entries".to_string())?;

    // End of Central Directory (22 bytes)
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
    drop(w);

    fs::rename(&tmp_path, path)
        .map_err(|e| format!("rename '{}' -> '{}': {e}", tmp_path.display(), path.display()))?;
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
    let bytes = fs::read(path).map_err(|e| format!("read partial npz '{}': {e}", path.display()))?;
    if bytes.len() < 22 {
        return Err(format!("'{}' is too short to be a valid ZIP/NPZ", path.display()));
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
    if cd_off.checked_add(cd_size).is_none_or(|end| end > bytes.len()) {
        return Err(format!("invalid central directory bounds in '{}'", path.display()));
    }

    let mut out = HashMap::with_capacity(n_entries);
    let mut pos = cd_off;
    for _ in 0..n_entries {
        if read_u32_le(&bytes, pos)? != 0x0201_4B50 {
            return Err(format!("corrupt central directory header at {pos}"));
        }
        let method = read_u16_le(&bytes, pos + 10)?;
        if method != 0 {
            return Err(format!("unsupported ZIP compression method {method} (expected STORE=0)"));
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
    let header = std::str::from_utf8(header_bytes)
        .map_err(|_| "non-UTF-8 NPY header".to_string())?;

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
    let mut vals = Vec::with_capacity(count);
    for chunk in payload.chunks_exact(4) {
        vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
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
    let s = std::str::from_utf8(trimmed)
        .map_err(|e| format!("invalid UTF-8 in meta.npy: {e}"))?;
    serde_json::from_str(s).map_err(|e| format!("parse meta.npy JSON: {e}"))
}

struct PartialResumeState {
    broad_rows: Vec<LabeledRow>,
    rollout_rows: Vec<LabeledRow>,
    prior_elapsed_s: f64,
    prior_upgraded_3ply_cubes: usize,
}

fn load_partial_resume(
    path: &Path,
    mode: BankMode,
    expected_seed: u64,
    max_broad: usize,
    max_rollout: usize,
) -> Result<PartialResumeState, String> {
    let entries = read_uncompressed_npz(path)?;
    let meta = decode_npy_meta_json(
        entries
            .get("meta.npy")
            .ok_or_else(|| "partial npz missing meta.npy".to_string())?,
    )?;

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

    let completed_broad = meta
        .get("completed_broad")
        .and_then(Value::as_u64)
        .ok_or_else(|| "partial meta missing 'completed_broad'".to_string())?
        as usize;
    let completed_hard = meta
        .get("completed_hard")
        .and_then(Value::as_u64)
        .ok_or_else(|| "partial meta missing 'completed_hard'".to_string())?
        as usize;
    let prior_elapsed_s = meta
        .get("elapsed_s")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let prior_upgraded_3ply_cubes = meta
        .get("upgraded_3ply_cubes")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;

    if completed_broad > max_broad || completed_hard > max_rollout {
        return Err(format!(
            "partial npz progress (broad={completed_broad}, hard+rival={completed_hard}) exceeds mined targets ({max_broad}, {max_rollout})"
        ));
    }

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

    let mut all_rows = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        let x = x_vals[i * feat_dim..(i + 1) * feat_dim].to_vec();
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
        all_rows.push(LabeledRow {
            x,
            tgt_scalar,
            tgt_prob5,
            w: w_vals[i],
            tag: tag_vals[i],
            upgraded_3ply_cube: false,
        });
    }

    let rollout_rows = all_rows.split_off(completed_broad);
    let broad_rows = all_rows;

    Ok(PartialResumeState {
        broad_rows,
        rollout_rows,
        prior_elapsed_s,
        prior_upgraded_3ply_cubes,
    })
}

#[allow(clippy::too_many_arguments)]
fn save_bank_npz(
    path: &Path,
    args: &CliArgs,
    model: &Model,
    broad_rows: &[LabeledRow],
    rollout_rows: &[LabeledRow],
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
) -> Result<[usize; 5], String> {
    let feat_dim = args.mode.feature_dim();
    let total_rows = broad_rows.len() + rollout_rows.len();
    let mut x_flat: Vec<f32> = Vec::with_capacity(total_rows * feat_dim);
    let mut tgt_flat: Vec<f32> = Vec::with_capacity(match args.mode {
        BankMode::Cubeful => total_rows,
        BankMode::Prob5 => total_rows * 5,
    });
    let mut w_flat: Vec<f32> = Vec::with_capacity(total_rows);
    let mut tag_flat: Vec<u8> = Vec::with_capacity(total_rows);

    let mut tag_counts = [0usize; 5];
    for row in broad_rows.iter().chain(rollout_rows.iter()) {
        debug_assert_eq!(row.x.len(), feat_dim);
        x_flat.extend_from_slice(&row.x);
        match args.mode {
            BankMode::Cubeful => tgt_flat.push(row.tgt_scalar),
            BankMode::Prob5 => tgt_flat.extend_from_slice(&row.tgt_prob5),
        }
        w_flat.push(row.w);
        tag_flat.push(row.tag);
        if (row.tag as usize) < tag_counts.len() {
            tag_counts[row.tag as usize] += 1;
        }
    }

    let hidden_sizes: Vec<usize> = model.hidden_sizes().to_vec();
    let completed_broad = broad_rows.len();
    let completed_hard = rollout_rows.len();
    let hard_rows_written = tag_counts[TAG_HARD_CONTACT as usize] + tag_counts[TAG_HARD_CUBE as usize];
    let rival_rows_written = tag_counts[TAG_RIVAL_CANDIDATE as usize];

    let meta_json = json!({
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
        "upgraded_3ply_cubes": upgraded_3ply_cubes,
        "tag_counts": {
            "broad_checker": tag_counts[TAG_BROAD_CHECKER as usize],
            "broad_cube": tag_counts[TAG_BROAD_CUBE as usize],
            "hard_contact": tag_counts[TAG_HARD_CONTACT as usize],
            "hard_cube": tag_counts[TAG_HARD_CUBE as usize],
            "rival_candidate": tag_counts[TAG_RIVAL_CANDIDATE as usize],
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
        "games_played": games_played,
        "threads": args.threads,
        "seed": args.seed,
        "mine_s": mine_s,
        "broad_s": broad_s,
        "hard_s": hard_s,
        "elapsed_s": elapsed_s,
    })
    .to_string();

    let x_npy = make_npy_f32(&[total_rows, feat_dim], &x_flat);
    let tgt_npy = match args.mode {
        BankMode::Cubeful => make_npy_f32(&[total_rows], &tgt_flat),
        BankMode::Prob5 => make_npy_f32(&[total_rows, 5], &tgt_flat),
    };
    let w_npy = make_npy_f32(&[total_rows], &w_flat);
    let tag_npy = make_npy_u8(&[total_rows], &tag_flat);
    let meta_npy = make_npy_utf8_bytes(&meta_json);

    write_uncompressed_npz(
        path,
        &[
            ("x.npy", &x_npy),
            ("tgt.npy", &tgt_npy),
            ("w.npy", &w_npy),
            ("tag.npy", &tag_npy),
            ("meta.npy", &meta_npy),
        ],
    )?;

    Ok(tag_counts)
}

// ============================================================================
// Main Orchestrator
// ============================================================================

fn run() -> Result<(), String> {
    install_signal_handlers();
    let args = parse_args()?;
    let t_start = Instant::now();
    let logger = MetricsLogger::new(args.metrics_log.as_deref())?;
    let partial_path = partial_npz_path(&args.out);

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

    // 3. Configure search engine (1 internal thread per outer rayon worker; shared 32 MB cache).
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
    cfg.cache_mb = 32;

    let mut engine = Engine::from_model(Arc::clone(&model), engine_mode)
        .map_err(|e| format!("build engine: {e}"))?
        .with_config(cfg)
        .map_err(|e| format!("configure engine: {e}"))?;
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
            "seed": args.seed,
            "resume": args.resume,
            "checkpoint_every_broad": args.checkpoint_every_broad,
            "checkpoint_every_hard": args.checkpoint_every_hard,
            "base_ckpt": args.model.display().to_string(),
            "save_path": args.out.display().to_string(),
            "partial_path": partial_path.display().to_string(),
            "bearoff": args.bearoff.as_ref().map(|p| p.display().to_string()),
            "argv": args.raw_argv,
        }),
    );

    eprintln!(
        "label_bank | mode={} model={} hidden={:?} broad={} hard={} trials={} trunc={} vr={} threads={} seed={} resume={}",
        args.mode.as_str(),
        args.model.display(),
        hidden_sizes,
        args.broad_positions,
        args.hard_positions,
        args.rollout_trials,
        args.rollout_truncate,
        args.rollout_vr_plies,
        args.threads,
        args.seed,
        args.resume,
    );

    // 4. Mine positions via deterministic self-play.
    let t_mine = Instant::now();
    let mined = mine_positions(
        &engine,
        args.mode,
        args.broad_positions,
        args.hard_positions,
        args.explore_prob,
        args.seed,
    )?;
    let mine_s = t_mine.elapsed().as_secs_f64();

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

    // 5. Optional resume from <out>.partial.npz.
    let mut broad_rows: Vec<LabeledRow> = Vec::with_capacity(n_broad);
    let mut rollout_rows: Vec<LabeledRow> = Vec::with_capacity(n_rollout);
    let mut prior_elapsed_s = 0.0f64;
    let mut upgraded_3ply_cubes = 0usize;

    if args.resume {
        if partial_path.exists() {
            let state =
                load_partial_resume(&partial_path, args.mode, args.seed, n_broad, n_rollout)?;
            broad_rows = state.broad_rows;
            rollout_rows = state.rollout_rows;
            prior_elapsed_s = state.prior_elapsed_s;
            upgraded_3ply_cubes = state.prior_upgraded_3ply_cubes;
            eprintln!(
                "resumed from {}: broad={}/{n_broad}, hard+rival={}/{n_rollout} (prior_elapsed={prior_elapsed_s:.2}s)",
                partial_path.display(),
                broad_rows.len(),
                rollout_rows.len(),
            );
        } else {
            eprintln!(
                "resume requested but '{}' not found; starting fresh",
                partial_path.display()
            );
        }
    }

    let resumed_initial = broad_rows.len() + rollout_rows.len();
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

    emit_progress("mine", true);

    // 6. Build all-core rayon pool for outer parallel labeling.
    let pool = build_all_core_pool(args.threads)
        .map_err(|e| format!("build thread pool ({} threads): {e}", args.threads))?;

    // 7. Label broad positions in interruptible sub-chunks (2-ply / 3-ply-cube on borderline).
    let t_broad = Instant::now();
    let mut last_ckpt_broad = broad_rows.len();
    let broad_subchunk = (args.threads * 2).max(1);
    let mut interrupted = stop_requested();

    while !interrupted && broad_rows.len() < n_broad {
        let start = broad_rows.len();
        let step_cap = if args.checkpoint_every_broad > 0 {
            let until_ckpt = args
                .checkpoint_every_broad
                .saturating_sub(start - last_ckpt_broad)
                .max(1);
            broad_subchunk.min(until_ckpt)
        } else {
            broad_subchunk
        };
        let end = (start + step_cap).min(n_broad);
        let slice = &mined.broad[start..end];

        let batch: Vec<LabeledRow> = pool.install(|| {
            slice
                .par_iter()
                .map_init(
                    || engine.new_scratch(),
                    |scratch, item| {
                        let res = label_broad_item(&engine, args.mode, item, scratch);
                        done_counter.fetch_add(1, Ordering::Relaxed);
                        emit_progress("broad", false);
                        res
                    },
                )
                .collect::<Result<Vec<_>, String>>()
        })?;

        for row in batch {
            if row.upgraded_3ply_cube {
                upgraded_3ply_cubes += 1;
            }
            broad_rows.push(row);
        }

        if stop_requested() {
            interrupted = true;
            break;
        }

        if args.checkpoint_every_broad > 0
            && broad_rows.len() - last_ckpt_broad >= args.checkpoint_every_broad
            && (broad_rows.len() < n_broad || n_rollout > 0)
        {
            let elapsed_now = prior_elapsed_s + t_start.elapsed().as_secs_f64();
            save_bank_npz(
                &partial_path,
                &args,
                &model,
                &broad_rows,
                &rollout_rows,
                n_broad,
                n_hard,
                n_rivals,
                upgraded_3ply_cubes,
                mined.games_played,
                mine_s,
                t_broad.elapsed().as_secs_f64(),
                0.0,
                elapsed_now,
                true,
            )?;
            last_ckpt_broad = broad_rows.len();
            logger.emit(
                "checkpoint",
                json!({
                    "kind": "partial",
                    "phase": "broad",
                    "path": partial_path.display().to_string(),
                    "resume_state_path": partial_path.display().to_string(),
                    "completed_broad": broad_rows.len(),
                    "completed_hard": rollout_rows.len(),
                    "items": broad_rows.len() + rollout_rows.len(),
                    "total_items": total_items,
                    "elapsed_s": elapsed_now,
                }),
            );
            eprintln!(
                "checkpoint saved: {} (broad={}/{n_broad}, hard+rival={}/{n_rollout})",
                partial_path.display(),
                broad_rows.len(),
                rollout_rows.len()
            );
        }
    }
    let broad_s = t_broad.elapsed().as_secs_f64();
    emit_progress("broad", true);
    eprintln!(
        "labeled {}/{n_broad} broad items in {broad_s:.2}s (3ply_cube_upgrades={upgraded_3ply_cubes})",
        broad_rows.len()
    );

    // 8. Label hard + rival positions in interruptible sub-chunks with truncated VR rollouts.
    let t_hard = Instant::now();
    let cancel = CancelToken::new();
    let truncate_plies = if args.rollout_truncate == 0 {
        None
    } else {
        Some(args.rollout_truncate)
    };
    let mut base_ro_cfg = RolloutConfig {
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

    let mut last_ckpt_hard = rollout_rows.len();
    let hard_subchunk = args.threads.max(1);

    while !interrupted && rollout_rows.len() < n_rollout {
        let start = rollout_rows.len();
        let remaining = n_rollout - start;
        let step_cap = if args.checkpoint_every_hard > 0 {
            let until_ckpt = args
                .checkpoint_every_hard
                .saturating_sub(start - last_ckpt_hard)
                .max(1);
            hard_subchunk.min(until_ckpt)
        } else {
            hard_subchunk
        };
        let end = (start + step_cap).min(n_rollout);
        let chunk_len = end - start;

        if remaining < args.threads && args.threads > 1 {
            // Small remaining tail: parallelize trials inside each single rollout across all cores.
            base_ro_cfg.threads = args.threads;
            for idx in start..end {
                if stop_requested() {
                    interrupted = true;
                    break;
                }
                let item = &rollout_items[idx];
                debug_assert!(item.kind.is_rollout());
                let item_seed = args.seed ^ SplitMix64::mix(idx as u64 + 1);
                let row = label_rollout_item(
                    &engine,
                    args.mode,
                    item,
                    &base_ro_cfg,
                    args.hard_weight,
                    item_seed,
                    &cancel,
                )?;
                rollout_rows.push(row);
                done_counter.fetch_add(1, Ordering::Relaxed);
                emit_progress("hard", false);
                if stop_requested() {
                    interrupted = true;
                    break;
                }
            }
        } else {
            // Parallelize across items on the all-core pool (1 thread per rollout).
            base_ro_cfg.threads = 1;
            let slice = &rollout_items[start..end];
            let batch: Vec<LabeledRow> = pool.install(|| {
                slice
                    .par_iter()
                    .enumerate()
                    .map(|(rel_idx, item)| {
                        debug_assert!(item.kind.is_rollout());
                        let abs_idx = start + rel_idx;
                        let item_seed = args.seed ^ SplitMix64::mix(abs_idx as u64 + 1);
                        let res = label_rollout_item(
                            &engine,
                            args.mode,
                            item,
                            &base_ro_cfg,
                            args.hard_weight,
                            item_seed,
                            &cancel,
                        );
                        done_counter.fetch_add(1, Ordering::Relaxed);
                        emit_progress("hard", false);
                        res
                    })
                    .collect::<Result<Vec<_>, String>>()
            })?;
            debug_assert_eq!(batch.len(), chunk_len);
            rollout_rows.extend(batch);
            if stop_requested() {
                interrupted = true;
                break;
            }
        }

        if interrupted {
            break;
        }

        if args.checkpoint_every_hard > 0
            && rollout_rows.len() - last_ckpt_hard >= args.checkpoint_every_hard
            && rollout_rows.len() < n_rollout
        {
            let elapsed_now = prior_elapsed_s + t_start.elapsed().as_secs_f64();
            save_bank_npz(
                &partial_path,
                &args,
                &model,
                &broad_rows,
                &rollout_rows,
                n_broad,
                n_hard,
                n_rivals,
                upgraded_3ply_cubes,
                mined.games_played,
                mine_s,
                broad_s,
                t_hard.elapsed().as_secs_f64(),
                elapsed_now,
                true,
            )?;
            last_ckpt_hard = rollout_rows.len();
            logger.emit(
                "checkpoint",
                json!({
                    "kind": "partial",
                    "phase": "hard",
                    "path": partial_path.display().to_string(),
                    "resume_state_path": partial_path.display().to_string(),
                    "completed_broad": broad_rows.len(),
                    "completed_hard": rollout_rows.len(),
                    "items": broad_rows.len() + rollout_rows.len(),
                    "total_items": total_items,
                    "elapsed_s": elapsed_now,
                }),
            );
            eprintln!(
                "checkpoint saved: {} (broad={}/{n_broad}, hard+rival={}/{n_rollout})",
                partial_path.display(),
                broad_rows.len(),
                rollout_rows.len()
            );
        }
    }
    let hard_s = t_hard.elapsed().as_secs_f64();
    emit_progress("hard", true);

    let final_elapsed = prior_elapsed_s + t_start.elapsed().as_secs_f64();

    // 9. Handle graceful interruption -> atomic <out>.partial.npz flush + clean exit.
    if interrupted && (broad_rows.len() < n_broad || rollout_rows.len() < n_rollout) {
        save_bank_npz(
            &partial_path,
            &args,
            &model,
            &broad_rows,
            &rollout_rows,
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

    // 10. Normal completion: atomically write final .npz and remove partial checkpoint.
    let tag_counts = save_bank_npz(
        &args.out,
        &args,
        &model,
        &broad_rows,
        &rollout_rows,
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
        "wrote {} ({total_rows} rows: broad_checker={}, broad_cube={}, hard_contact={}, hard_cube={}, rival={}) in {final_elapsed:.2}s",
        args.out.display(),
        tag_counts[0],
        tag_counts[1],
        tag_counts[2],
        tag_counts[3],
        tag_counts[4],
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
