//! Pure-Rust parallel builder for PureTD's `"BGBO"` v1 bearoff tables.
//!
//! Computes:
//! 1. The one-sided table over all `C(21, 6) = 54,264` positions (`<= 15` checkers
//!    on points 1..=6):
//!    - `f[n][24]`: distribution of rolls to bear all checkers off (minimizing
//!      expected rolls to clear, tie-broken lexicographically on successor counts).
//!    - `g[n][24]`: distribution of rolls to first checker off (minimizing
//!      expected rolls to first checker off, tie-broken lexicographically on
//!      successor counts).
//! 2. The two-sided exact expectimax table (`TS_MAX = 8`, `C(14, 6) = 3,003`
//!    positions):
//!    - `P[n_ts][n_ts]`: exact cubeless win probability for the on-roll player.
//!    - `V[n_ts][n_ts][3]`: exact cubeful money equity per unit cube (with the
//!      on-roll player's double window folded in) for `[CENTERED, MINE, THEIRS]`.
//!
//! Writes the exact little-endian `"BGBO"` v1 flat binary layout expected by
//! `c_api/puretd_janowski.c:bgc_bearoff_open` and `puretd_search::bearoff::BearoffStore`.

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use puretd_sys::{get_legal_plays, BoardState, Play, MAX_PLAYS, WHITE};
use rayon::prelude::*;

const R_MAX: usize = 24;
const N_POINTS: usize = 6;
const N_CHECKERS: usize = 15;
const TS_MAX: usize = 8;

const PERSP_CENTERED: usize = 0;
const PERSP_MINE: usize = 1;
const PERSP_THEIRS: usize = 2;

/// 21 unordered dice pairs `(d1, d2)` with `1 <= d1 <= d2 <= 6` and probabilities.
const DICE: [(i32, i32, f64); 21] = [
    (1, 1, 1.0 / 36.0),
    (1, 2, 2.0 / 36.0),
    (1, 3, 2.0 / 36.0),
    (1, 4, 2.0 / 36.0),
    (1, 5, 2.0 / 36.0),
    (1, 6, 2.0 / 36.0),
    (2, 2, 1.0 / 36.0),
    (2, 3, 2.0 / 36.0),
    (2, 4, 2.0 / 36.0),
    (2, 5, 2.0 / 36.0),
    (2, 6, 2.0 / 36.0),
    (3, 3, 1.0 / 36.0),
    (3, 4, 2.0 / 36.0),
    (3, 5, 2.0 / 36.0),
    (3, 6, 2.0 / 36.0),
    (4, 4, 1.0 / 36.0),
    (4, 5, 2.0 / 36.0),
    (4, 6, 2.0 / 36.0),
    (5, 5, 1.0 / 36.0),
    (5, 6, 2.0 / 36.0),
    (6, 6, 1.0 / 36.0),
];

/// Pascal's triangle `nc[k][s] = C(s + k, k)` for lexicographic combinatorial ranking.
fn build_nc() -> [[usize; N_CHECKERS + 1]; N_POINTS + 1] {
    let mut nc = [[0usize; N_CHECKERS + 1]; N_POINTS + 1];
    for k in 0..=N_POINTS {
        for s in 0..=N_CHECKERS {
            nc[k][s] = if k == 0 {
                1
            } else {
                nc[k - 1][s] + if s > 0 { nc[k][s - 1] } else { 0 }
            };
        }
    }
    nc
}

#[inline]
fn bo_rank(nc: &[[usize; N_CHECKERS + 1]; N_POINTS + 1], c: &[u8; 6], nmax: usize) -> usize {
    let mut rank = 0usize;
    let mut rem = nmax;
    for i in 0..N_POINTS {
        let ci = c[i] as usize;
        rank += nc[N_POINTS - i][rem] - nc[N_POINTS - i][rem - ci];
        rem -= ci;
    }
    rank
}

#[inline]
fn pips_of(c: &[u8; 6]) -> usize {
    let mut s = 0usize;
    for (i, &v) in c.iter().enumerate() {
        s += (i + 1) * (v as usize);
    }
    s
}

/// Enumerate all 6-tuples with `sum <= nmax` in lexicographic order, then stably
/// sort by ascending pip count (identical to `bearoff._all_positions` / `_ts_positions`).
fn enumerate_positions(nmax: usize) -> Vec<[u8; 6]> {
    let mut out = Vec::new();
    for c1 in 0..=nmax {
        for c2 in 0..=(nmax - c1) {
            for c3 in 0..=(nmax - c1 - c2) {
                for c4 in 0..=(nmax - c1 - c2 - c3) {
                    for c5 in 0..=(nmax - c1 - c2 - c3 - c4) {
                        for c6 in 0..=(nmax - c1 - c2 - c3 - c4 - c5) {
                            out.push([c1 as u8, c2 as u8, c3 as u8, c4 as u8, c5 as u8, c6 as u8]);
                        }
                    }
                }
            }
        }
    }
    out.sort_by_key(pips_of);
    out
}

/// Build lookup table from combinatorial rank -> position index in `positions`.
fn build_rank_index(
    nc: &[[usize; N_CHECKERS + 1]; N_POINTS + 1],
    positions: &[[u8; 6]],
    nmax: usize,
) -> Vec<usize> {
    let mut idx = vec![usize::MAX; positions.len()];
    for (i, c) in positions.iter().enumerate() {
        let r = bo_rank(nc, c, nmax);
        debug_assert_eq!(idx[r], usize::MAX);
        idx[r] = i;
    }
    idx
}

#[inline]
fn parked_board(counts: &[u8; 6]) -> BoardState {
    let mut st = BoardState {
        points: [0; 24],
        bar: [0; 2],
        off: [0; 2],
        turn: WHITE,
    };
    for j in 0..N_POINTS {
        st.points[j] = i32::from(counts[j]);
    }
    st.points[23] = -15;
    st
}

#[inline]
fn counts_from_board(s: &BoardState) -> [u8; 6] {
    let mut c = [0u8; 6];
    for j in 0..N_POINTS {
        let q = s.points[j];
        c[j] = if q > 0 { q as u8 } else { 0 };
    }
    c
}

struct OneSidedTable {
    positions: Vec<[u8; 6]>,
    f: Vec<[f64; R_MAX]>,
    g: Vec<[f64; R_MAX]>,
}

fn build_one_sided(nc: &[[usize; N_CHECKERS + 1]; N_POINTS + 1]) -> OneSidedTable {
    let positions = enumerate_positions(N_CHECKERS);
    let n = positions.len();
    assert_eq!(n, nc[N_POINTS][N_CHECKERS]);
    let rank_idx = build_rank_index(nc, &positions, N_CHECKERS);

    let max_pips = N_CHECKERS * N_POINTS;
    let mut by_pip: Vec<Vec<usize>> = vec![Vec::new(); max_pips + 1];
    for (i, c) in positions.iter().enumerate() {
        by_pip[pips_of(c)].push(i);
    }

    let mut f = vec![[0.0_f64; R_MAX]; n];
    let mut g = vec![[0.0_f64; R_MAX]; n];
    let mut mu = vec![0.0_f64; n];
    let mut mu_g = vec![0.0_f64; n];

    type OsRowResult = (usize, [f64; R_MAX], [f64; R_MAX], f64, f64);

    // Pip level 0 is [0,0,0,0,0,0]: f == 0, g == 0, mu == 0, mu_g == 0 by convention.
    for indices in by_pip.iter().skip(1) {
        if indices.is_empty() {
            continue;
        }
        // Every legal play strictly lowers pips, so all positions in this pip wave
        // depend strictly on finalized earlier waves and are independent of each other.
        let results: Vec<OsRowResult> = indices
            .par_iter()
            .map_init(
                || vec![Play::default(); MAX_PLAYS].into_boxed_slice(),
                |plays, &i| {
                    let counts = &positions[i];
                    let state = parked_board(counts);
                    let mut fi = [0.0_f64; R_MAX];
                    let mut gi = [0.0_f64; R_MAX];
                    let mut mi = 1.0_f64;
                    let mut mgi = 1.0_f64;

                    for &(d1, d2, pd) in &DICE {
                        let nplays = get_legal_plays(&state, d1, d2, plays);
                        debug_assert!(nplays > 0);

                        let mut best_mu = f64::INFINITY;
                        let mut best_sc = [u8::MAX; 6];
                        let mut best_k = 0usize;

                        let mut best_g_mu = f64::INFINITY;
                        let mut best_g_sc = [u8::MAX; 6];
                        let mut best_g_k = 0usize;
                        let mut best_g_noff = 0i32;

                        for play in &plays[..nplays] {
                            let s = &play.resulting_state;
                            let sc = counts_from_board(s);
                            let k = rank_idx[bo_rank(nc, &sc, N_CHECKERS)];

                            let cur_mu = mu[k];
                            if cur_mu < best_mu || (cur_mu == best_mu && sc < best_sc) {
                                best_mu = cur_mu;
                                best_sc = sc;
                                best_k = k;
                            }

                            let n_off = s.off[WHITE as usize];
                            let cur_g_mu = if n_off != 0 { 0.0 } else { mu_g[k] };
                            if cur_g_mu < best_g_mu || (cur_g_mu == best_g_mu && sc < best_g_sc) {
                                best_g_mu = cur_g_mu;
                                best_g_sc = sc;
                                best_g_k = k;
                                best_g_noff = n_off;
                            }
                        }

                        if best_sc == [0; 6] {
                            fi[0] += pd;
                        } else {
                            let fk = &f[best_k];
                            for r in 1..R_MAX {
                                fi[r] += pd * fk[r - 1];
                            }
                            mi += pd * mu[best_k];
                        }

                        if best_g_noff > 0 {
                            gi[0] += pd;
                        } else {
                            let gk = &g[best_g_k];
                            for r in 1..R_MAX {
                                gi[r] += pd * gk[r - 1];
                            }
                            mgi += pd * mu_g[best_g_k];
                        }
                    }

                    (i, fi, gi, mi, mgi)
                },
            )
            .collect();

        for (i, fi, gi, mi, mgi) in results {
            f[i] = fi;
            g[i] = gi;
            mu[i] = mi;
            mu_g[i] = mgi;
        }
    }

    OneSidedTable { positions, f, g }
}

struct TwoSidedTable {
    positions: Vec<[u8; 6]>,
    p: Vec<f64>,      // [n_ts * n_ts]
    v: Vec<[f64; 3]>, // [n_ts * n_ts]
}

struct TsSuccs {
    clears: [bool; 21],
    /// Flat list of non-clearing unique successor indices per dice roll `0..21`.
    rolls: [Vec<u16>; 21],
}

fn build_two_sided(nc: &[[usize; N_CHECKERS + 1]; N_POINTS + 1]) -> TwoSidedTable {
    let positions = enumerate_positions(TS_MAX);
    let n = positions.len();
    assert_eq!(n, nc[N_POINTS][TS_MAX]);
    let rank_idx = build_rank_index(nc, &positions, TS_MAX);
    let zero = rank_idx[bo_rank(nc, &[0; 6], TS_MAX)];
    assert_eq!(zero, 0);

    let pips: Vec<usize> = positions.iter().map(pips_of).collect();

    // Precompute deduplicated non-clearing successor lists and clearing flags per (pos, die).
    let succs: Vec<TsSuccs> = positions
        .par_iter()
        .enumerate()
        .map_init(
            || vec![Play::default(); MAX_PLAYS].into_boxed_slice(),
            |plays, (i, counts)| {
                let mut clears = [false; 21];
                let mut rolls: [Vec<u16>; 21] = std::array::from_fn(|_| Vec::new());
                if i == zero {
                    return TsSuccs { clears, rolls };
                }
                let state = parked_board(counts);
                for (di, &(d1, d2, _)) in DICE.iter().enumerate() {
                    let nplays = get_legal_plays(&state, d1, d2, plays);
                    let mut ss = Vec::with_capacity(nplays);
                    for play in &plays[..nplays] {
                        let sc = counts_from_board(&play.resulting_state);
                        let s = rank_idx[bo_rank(nc, &sc, TS_MAX)];
                        if s == zero {
                            clears[di] = true;
                        } else {
                            ss.push(s as u16);
                        }
                    }
                    if !clears[di] {
                        ss.sort_unstable();
                        ss.dedup();
                        rolls[di] = ss;
                    }
                }
                TsSuccs { clears, rolls }
            },
        )
        .collect();

    // Group non-zero positions by pip count so we can iterate waves of total_pips = pips[ia] + pips[ib].
    let max_single_pips = TS_MAX * N_POINTS;
    let mut pos_by_pip: Vec<Vec<usize>> = vec![Vec::new(); max_single_pips + 1];
    for i in 1..n {
        pos_by_pip[pips[i]].push(i);
    }

    let mut p_tab = vec![0.0_f64; n * n];
    let mut v_tab = vec![[0.0_f64; 3]; n * n];

    let max_total_pips = 2 * max_single_pips;
    let mut wave_pairs: Vec<(usize, usize)> = Vec::new();
    for total_pips in 2..=max_total_pips {
        wave_pairs.clear();
        let pa_lo = total_pips.saturating_sub(max_single_pips).max(1);
        let pa_hi = (total_pips - 1).min(max_single_pips);
        // Order by ib outer so P[ib, *] and V[ib, *] stay L1-resident across adjacent pairs.
        for pa in pa_lo..=pa_hi {
            let pb = total_pips - pa;
            let as_list = &pos_by_pip[pa];
            let bs_list = &pos_by_pip[pb];
            for &ib in bs_list {
                for &ia in as_list {
                    wave_pairs.push((ia, ib));
                }
            }
        }
        if wave_pairs.is_empty() {
            continue;
        }

        let wave_out: Vec<(usize, usize, f64, [f64; 3])> = wave_pairs
            .par_iter()
            .map(|&(ia, ib)| {
                let sa = &succs[ia];
                let pb_row = &p_tab[ib * n..(ib + 1) * n];
                let vb_row = &v_tab[ib * n..(ib + 1) * n];

                let mut acc = 0.0_f64;
                let mut wnd = [0.0_f64; 3];

                for (di, &(_, _, pd)) in DICE.iter().enumerate() {
                    if sa.clears[di] {
                        acc += pd;
                        wnd[0] += pd;
                        wnd[1] += pd;
                        wnd[2] += pd;
                        continue;
                    }
                    let mut min_p = f64::INFINITY;
                    let mut m0 = f64::INFINITY;
                    let mut m1 = f64::INFINITY;
                    let mut m2 = f64::INFINITY;
                    for &s in &sa.rolls[di] {
                        let s = s as usize;
                        let ps = pb_row[s];
                        if ps < min_p {
                            min_p = ps;
                        }
                        let vs = vb_row[s];
                        if vs[0] < m0 {
                            m0 = vs[0];
                        }
                        if vs[1] < m1 {
                            m1 = vs[1];
                        }
                        if vs[2] < m2 {
                            m2 = vs[2];
                        }
                    }
                    acc += pd * (1.0 - min_p);
                    wnd[PERSP_CENTERED] += pd * (-m0);
                    wnd[PERSP_MINE] += pd * (-m2);
                    wnd[PERSP_THEIRS] += pd * (-m1);
                }

                let dt = 2.0 * wnd[PERSP_THEIRS];
                let dt_capped = if dt < 1.0 { dt } else { 1.0 };
                let v_cell = [
                    if wnd[PERSP_CENTERED] > dt_capped {
                        wnd[PERSP_CENTERED]
                    } else {
                        dt_capped
                    },
                    if wnd[PERSP_MINE] > dt_capped {
                        wnd[PERSP_MINE]
                    } else {
                        dt_capped
                    },
                    wnd[PERSP_THEIRS],
                ];
                (ia, ib, acc, v_cell)
            })
            .collect();

        for (ia, ib, acc, v_cell) in wave_out {
            let idx = ia * n + ib;
            p_tab[idx] = acc;
            v_tab[idx] = v_cell;
        }
    }

    TwoSidedTable {
        positions,
        p: p_tab,
        v: v_tab,
    }
}

fn write_bgbo(path: &Path, os: &OneSidedTable, ts: &TwoSidedTable) -> std::io::Result<u64> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("bin.tmp.{}", std::process::id()));
    {
        let file = File::create(&tmp)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);

        // Header: "BGBO", version=1, n_os, R_MAX, n_ts, ts_max (all little-endian u32)
        w.write_all(b"BGBO")?;
        w.write_all(&1u32.to_le_bytes())?;
        w.write_all(&(os.positions.len() as u32).to_le_bytes())?;
        w.write_all(&(R_MAX as u32).to_le_bytes())?;
        w.write_all(&(ts.positions.len() as u32).to_le_bytes())?;
        w.write_all(&(TS_MAX as u32).to_le_bytes())?;

        // os_counts: uint8[n_os][6]
        for c in &os.positions {
            w.write_all(c)?;
        }
        // f: float32[n_os][R_MAX]
        for row in &os.f {
            for &val in row {
                w.write_all(&(val as f32).to_le_bytes())?;
            }
        }
        // g: float32[n_os][R_MAX]
        for row in &os.g {
            for &val in row {
                w.write_all(&(val as f32).to_le_bytes())?;
            }
        }
        // ts_counts: uint8[n_ts][6]
        for c in &ts.positions {
            w.write_all(c)?;
        }
        // P: float32[n_ts][n_ts]
        for &val in &ts.p {
            w.write_all(&(val as f32).to_le_bytes())?;
        }
        // V: float32[n_ts][n_ts][3]
        for cell in &ts.v {
            for &val in cell {
                w.write_all(&(val as f32).to_le_bytes())?;
            }
        }
        w.flush()?;
    }
    fs::rename(&tmp, path)?;
    Ok(fs::metadata(path)?.len())
}

fn default_output_path() -> PathBuf {
    // CARGO_MANIFEST_DIR is `<repo>/rust/puretd-search`
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local-exports/bg_bearoff_c.bin")
}

fn main() {
    let out_path = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(default_output_path);

    let t_total = Instant::now();
    let nc = build_nc();

    let t_os = Instant::now();
    let os = build_one_sided(&nc);
    let dt_os = t_os.elapsed();
    println!(
        "One-sided table: n_os={} (R_MAX={}) built in {:.3}s",
        os.positions.len(),
        R_MAX,
        dt_os.as_secs_f64()
    );

    let t_ts = Instant::now();
    let ts = build_two_sided(&nc);
    let dt_ts = t_ts.elapsed();
    println!(
        "Two-sided table: n_ts={} (TS_MAX={}) built in {:.3}s",
        ts.positions.len(),
        TS_MAX,
        dt_ts.as_secs_f64()
    );

    let t_io = Instant::now();
    let bytes = write_bgbo(&out_path, &os, &ts).expect("failed to write BGBO table");
    let dt_io = t_io.elapsed();
    let expected = 24
        + os.positions.len() * 6
        + 2 * os.positions.len() * R_MAX * 4
        + ts.positions.len() * 6
        + ts.positions.len() * ts.positions.len() * 4
        + ts.positions.len() * ts.positions.len() * 12;
    assert_eq!(bytes as usize, expected, "unexpected BGBO file size");

    println!(
        "Wrote {} ({} bytes) in {:.3}s; total {:.3}s",
        out_path.display(),
        bytes,
        dt_io.as_secs_f64(),
        t_total.elapsed().as_secs_f64()
    );
}
