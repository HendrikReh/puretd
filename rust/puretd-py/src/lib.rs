//! Thin localized PyO3 harness (`puretd_rs._puretd_rs`) over `puretd-search`.
//!
//! Releases the Python GIL for all neural-net, expectimax, and rollout work,
//! re-acquires the GIL strictly on the calling thread for streaming callbacks,
//! and polls `py.check_signals()` to support prompt `KeyboardInterrupt` cancellation.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use puretd_nn::{EngineKind, Model};
use puretd_search::{
    AnalysisPreset, BearoffStore, CancelToken, CandidateRolloutStats, CubeDecision, CubeEval,
    CubeLevels, CubeOwner, CubeRolloutProgress, CubeRolloutResult, CubeState, DepthUpdate, Engine,
    EngineMode, MatchContext, MatchCubeDecision, MatchCubeOwner, MatchDepthUpdate, MatchScoredMove,
    MoveFilter, RolloutCandidateResult, RolloutConfig, RolloutPreset, RolloutProgress,
    RolloutResult, ScoredMove, SearchConfig, SearchError, SearchScratch, VrBatchConfig,
    DEFAULT_CACHE_MB, DEFAULT_JANOWSKI_X,
};
use puretd_sys::{BoardState, Play};
use pyo3::exceptions::{PyKeyboardInterrupt, PyRuntimeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

// ── Shared mmap BearoffStore cache ──────────────────────────────────────────

fn bearoff_cache() -> &'static Mutex<HashMap<PathBuf, Arc<BearoffStore>>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<BearoffStore>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn load_shared_bearoff(path: &str) -> PyResult<Arc<BearoffStore>> {
    let pb = PathBuf::from(path);
    let key = std::fs::canonicalize(&pb).unwrap_or(pb.clone());
    let mut map = bearoff_cache()
        .lock()
        .map_err(|_| PyRuntimeError::new_err("bearoff cache mutex poisoned"))?;
    if let Some(store) = map.get(&key) {
        return Ok(Arc::clone(store));
    }
    let store =
        Arc::new(BearoffStore::open(&pb).map_err(|e| {
            PyRuntimeError::new_err(format!("failed to open bearoff '{path}': {e}"))
        })?);
    map.insert(key, Arc::clone(&store));
    Ok(store)
}

// ── Error & enum helpers ────────────────────────────────────────────────────

fn search_err_to_py(err: SearchError) -> PyErr {
    match err {
        SearchError::Cancelled => PyKeyboardInterrupt::new_err("PureTD search cancelled"),
        SearchError::InvalidArguments(msg) | SearchError::IncompatibleModel(msg) => {
            PyValueError::new_err(msg)
        }
        SearchError::UnsupportedMode => {
            PyValueError::new_err("unsupported engine mode for this operation")
        }
        SearchError::MissingCube => {
            PyValueError::new_err("cube state is required for cubeful evaluation")
        }
        SearchError::UnsupportedDepth(d) => {
            PyValueError::new_err(format!("unsupported search depth: {d} (expected 0..=2)"))
        }
        SearchError::TerminalPosition => {
            PyValueError::new_err("position is already terminal (game over)")
        }
        SearchError::Bgnv(e) => PyRuntimeError::new_err(format!("BGNV model error: {e}")),
        SearchError::Sys(e) => PyRuntimeError::new_err(format!("sys error: {e}")),
    }
}

fn mode_name(mode: EngineMode) -> &'static str {
    match mode {
        EngineMode::Prob => "prob",
        EngineMode::Equity => "equity",
        EngineMode::Cubeful => "cubeful",
        EngineMode::Prob5 => "prob5",
        EngineMode::Prob5Jan => "prob5jan",
    }
}

fn output_mode_name(mode: EngineMode) -> &'static str {
    match mode {
        EngineMode::Prob => "probability",
        EngineMode::Equity | EngineMode::Cubeful | EngineMode::Prob5Jan => "equity",
        EngineMode::Prob5 => "prob5",
    }
}

fn cube_decision_name(dec: CubeDecision) -> &'static str {
    match dec {
        CubeDecision::NoDouble => "no_double",
        CubeDecision::DoubleTake => "double_take",
        CubeDecision::DoublePass => "double_pass",
        CubeDecision::TooGoodToDouble => "too_good",
        CubeDecision::CannotDouble => "cannot_double",
    }
}

fn parse_analysis_preset(name: &str) -> PyResult<AnalysisPreset> {
    match name.to_ascii_lowercase().as_str() {
        "analysis-1ply" | "analysis_1ply" | "1ply" => Ok(AnalysisPreset::Analysis1Ply),
        "analysis-2ply" | "analysis_2ply" | "2ply" => Ok(AnalysisPreset::Analysis2Ply),
        "play-2ply" | "play_2ply" => Ok(AnalysisPreset::Play2Ply),
        "exact" => Ok(AnalysisPreset::Exact),
        "analysis-3ply-cube" | "analysis_3ply_cube" | "3ply-cube" | "3ply_cube" | "3ply" => {
            Ok(AnalysisPreset::Analysis3PlyCube)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown analysis preset '{other}' (expected analysis-1ply, analysis-2ply, play-2ply, exact, analysis-3ply-cube)"
        ))),
    }
}

fn parse_rollout_preset(name: &str) -> PyResult<RolloutPreset> {
    match name.to_ascii_lowercase().as_str() {
        "fast" | "rollout-fast" | "rollout_fast" => Ok(RolloutPreset::Fast),
        "std" | "standard" | "rollout-std" | "rollout_std" => Ok(RolloutPreset::Std),
        "deep" | "rollout-deep" | "rollout_deep" => Ok(RolloutPreset::Deep),
        other => Err(PyValueError::new_err(format!(
            "unknown rollout preset '{other}' (expected fast, std, deep)"
        ))),
    }
}

fn parse_move_filter(obj: &Bound<'_, PyAny>) -> PyResult<MoveFilter> {
    if obj.is_none() {
        return Ok(MoveFilter::ALL);
    }
    if obj.is_instance_of::<PyString>() {
        let s: String = obj.extract()?;
        return match s.to_ascii_lowercase().as_str() {
            "all" | "exact" => Ok(MoveFilter::ALL),
            "analysis-1ply" => Ok(MoveFilter::analysis_1ply()),
            "analysis-2ply-root" => Ok(MoveFilter::analysis_2ply_root()),
            "analysis-2ply-l1" => Ok(MoveFilter::analysis_2ply_l1()),
            "play-2ply-root" => Ok(MoveFilter::play_2ply_root()),
            "play-2ply-l1" => Ok(MoveFilter::play_2ply_l1()),
            "analysis-3ply-cube-l1" => Ok(MoveFilter::analysis_3ply_cube_l1()),
            "analysis-3ply-cube-l2" => Ok(MoveFilter::analysis_3ply_cube_l2()),
            other => Err(PyValueError::new_err(format!(
                "unknown move filter name '{other}'"
            ))),
        };
    }
    if obj.is_instance_of::<PyFloat>() || obj.is_instance_of::<PyInt>() {
        let thresh: f32 = obj.extract()?;
        return MoveFilter::from_root_thresh(thresh).map_err(search_err_to_py);
    }
    if obj.is_instance_of::<PyTuple>() {
        if let Ok((min_keep, max_keep, thresh)) = obj.extract::<(u8, u8, f32)>() {
            if thresh.is_nan() || thresh < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "MoveFilter thresh must be >= 0.0, got {thresh}"
                )));
            }
            return Ok(MoveFilter {
                min_keep,
                max_keep,
                thresh,
            });
        }
    }
    if let Ok(dict) = obj.downcast::<PyDict>() {
        let min_keep: u8 = dict
            .get_item("min_keep")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(1);
        let max_keep: u8 = dict
            .get_item("max_keep")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(u8::MAX);
        let thresh: f32 = dict
            .get_item("thresh")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(f32::INFINITY);
        if thresh.is_nan() || thresh < 0.0 {
            return Err(PyValueError::new_err(format!(
                "MoveFilter thresh must be >= 0.0, got {thresh}"
            )));
        }
        return Ok(MoveFilter {
            min_keep,
            max_keep,
            thresh,
        });
    }
    Err(PyValueError::new_err(
        "filter must be None, float threshold, (min_keep, max_keep, thresh), dict, or preset name",
    ))
}

// ── Python <-> Rust board / cube / match conversions ────────────────────────

fn extract_board(obj: &Bound<'_, PyAny>) -> PyResult<BoardState> {
    if obj.is_instance_of::<PyTuple>() {
        if let Ok((points, bar, off, turn)) = obj.extract::<([i32; 24], [i32; 2], [i32; 2], i32)>()
        {
            return validate_board(BoardState {
                points,
                bar,
                off,
                turn,
            });
        }
    }
    let py = obj.py();
    let points: [i32; 24] = obj.getattr(intern!(py, "points"))?.extract()?;
    let bar: [i32; 2] = obj.getattr(intern!(py, "bar"))?.extract()?;
    let off: [i32; 2] = obj.getattr(intern!(py, "off"))?.extract()?;
    let turn: i32 = obj.getattr(intern!(py, "turn"))?.extract()?;
    validate_board(BoardState {
        points,
        bar,
        off,
        turn,
    })
}

fn validate_board(board: BoardState) -> PyResult<BoardState> {
    if board.turn != 0 && board.turn != 1 {
        return Err(PyValueError::new_err(format!(
            "invalid board.turn {} (expected 0 or 1)",
            board.turn
        )));
    }
    Ok(board)
}

fn extract_cube(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<CubeState>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let (owner_i, value_i, jacoby): (i32, i32, bool) = if obj.is_instance_of::<PyTuple>() {
        if let Ok(tup) = obj.extract::<(i32, i32, bool)>() {
            tup
        } else {
            let py = obj.py();
            let owner: i32 = obj.getattr(intern!(py, "cube_owner"))?.extract()?;
            let value: i32 = obj.getattr(intern!(py, "cube_value"))?.extract()?;
            let jacoby: bool = obj.getattr(intern!(py, "jacoby"))?.extract()?;
            (owner, value, jacoby)
        }
    } else {
        let py = obj.py();
        let owner: i32 = obj.getattr(intern!(py, "cube_owner"))?.extract()?;
        let value: i32 = obj.getattr(intern!(py, "cube_value"))?.extract()?;
        let jacoby: bool = obj.getattr(intern!(py, "jacoby"))?.extract()?;
        (owner, value, jacoby)
    };
    if value_i <= 0 {
        return Err(PyValueError::new_err(format!(
            "invalid cube_value {value_i}"
        )));
    }
    let owner = CubeOwner::from_c(owner_i).map_err(search_err_to_py)?;
    let cube = CubeState::new(owner, value_i as u32, jacoby);
    cube.validate().map_err(search_err_to_py)?;
    Ok(Some(cube))
}

fn parse_match_cube_owner(obj: &Bound<'_, PyAny>) -> PyResult<MatchCubeOwner> {
    if obj.is_instance_of::<PyInt>() {
        let i: i32 = obj.extract()?;
        return match i {
            0 => Ok(MatchCubeOwner::Centered),
            1 => Ok(MatchCubeOwner::Mine),
            2 => Ok(MatchCubeOwner::Theirs),
            other => Err(PyValueError::new_err(format!(
                "invalid match cube_owner {other} (expected 0=centered, 1=mine, 2=theirs)"
            ))),
        };
    }
    if obj.is_instance_of::<PyString>() {
        let s: String = obj.extract()?;
        return match s.to_ascii_lowercase().as_str() {
            "centered" | "center" => Ok(MatchCubeOwner::Centered),
            "mine" | "me" | "on_roll" => Ok(MatchCubeOwner::Mine),
            "theirs" | "opp" | "opponent" => Ok(MatchCubeOwner::Theirs),
            other => Err(PyValueError::new_err(format!(
                "invalid match cube_owner '{other}'"
            ))),
        };
    }
    Err(PyValueError::new_err(
        "match cube_owner must be int (0/1/2) or str ('centered'/'mine'/'theirs')",
    ))
}

fn extract_match_ctx(obj: &Bound<'_, PyAny>) -> PyResult<MatchContext> {
    if let Ok(dict) = obj.downcast::<PyDict>() {
        let my_away: u8 = dict
            .get_item("my_away")?
            .ok_or_else(|| PyValueError::new_err("match_ctx missing 'my_away'"))?
            .extract()?;
        let opp_away: u8 = dict
            .get_item("opp_away")?
            .ok_or_else(|| PyValueError::new_err("match_ctx missing 'opp_away'"))?
            .extract()?;
        let cube_value: u8 = dict
            .get_item("cube_value")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(1);
        let cube_owner = match dict.get_item("cube_owner")? {
            Some(v) => parse_match_cube_owner(&v)?,
            None => MatchCubeOwner::Centered,
        };
        let crawford: bool = dict
            .get_item("crawford")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(false);
        return Ok(MatchContext {
            my_away,
            opp_away,
            cube_value,
            cube_owner,
            crawford,
        });
    }
    if let Ok(tup) = obj.downcast::<PyTuple>() {
        if tup.len() == 5 {
            let my_away: u8 = tup.get_item(0)?.extract()?;
            let opp_away: u8 = tup.get_item(1)?.extract()?;
            let cube_value: u8 = tup.get_item(2)?.extract()?;
            let cube_owner = parse_match_cube_owner(&tup.get_item(3)?)?;
            let crawford: bool = tup.get_item(4)?.extract()?;
            return Ok(MatchContext {
                my_away,
                opp_away,
                cube_value,
                cube_owner,
                crawford,
            });
        }
    }
    let my_away: u8 = obj.getattr("my_away")?.extract()?;
    let opp_away: u8 = obj.getattr("opp_away")?.extract()?;
    let cube_value: u8 = obj.getattr("cube_value")?.extract()?;
    let cube_owner = parse_match_cube_owner(&obj.getattr("cube_owner")?)?;
    let crawford: bool = obj.getattr("crawford")?.extract()?;
    Ok(MatchContext {
        my_away,
        opp_away,
        cube_value,
        cube_owner,
        crawford,
    })
}

fn extract_cube_eval_hint(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<CubeEval>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let dict = obj.downcast::<PyDict>().map_err(|_| {
        PyValueError::new_err("hint must be None or a cube_eval dict returned by offer_double")
    })?;
    let plies: u8 = dict
        .get_item("plies")?
        .ok_or_else(|| PyValueError::new_err("hint missing 'plies'"))?
        .extract()?;
    let v_no_double: f64 = dict
        .get_item("v_no_double")?
        .ok_or_else(|| PyValueError::new_err("hint missing 'v_no_double'"))?
        .extract()?;
    let v_double_take: f64 = dict
        .get_item("v_double_take")?
        .ok_or_else(|| PyValueError::new_err("hint missing 'v_double_take'"))?
        .extract()?;
    let v_double_pass: f64 = dict
        .get_item("v_double_pass")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(1.0);
    let should_double: bool = dict
        .get_item("should_double")?
        .ok_or_else(|| PyValueError::new_err("hint missing 'should_double'"))?
        .extract()?;
    let should_take: bool = dict
        .get_item("should_take")?
        .ok_or_else(|| PyValueError::new_err("hint missing 'should_take'"))?
        .extract()?;
    let dec_str: String = dict
        .get_item("decision")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_else(|| "no_double".to_string());
    let decision = match dec_str.as_str() {
        "no_double" => CubeDecision::NoDouble,
        "double_take" => CubeDecision::DoubleTake,
        "double_pass" => CubeDecision::DoublePass,
        "too_good" => CubeDecision::TooGoodToDouble,
        "cannot_double" => CubeDecision::CannotDouble,
        _ => CubeDecision::NoDouble,
    };
    Ok(Some(CubeEval {
        plies,
        v_no_double,
        v_double_take,
        v_double_pass,
        should_double,
        should_take,
        decision,
    }))
}

fn board_to_py<'py>(py: Python<'py>, b: &BoardState) -> PyResult<Bound<'py, PyTuple>> {
    let pts = PyTuple::new(py, b.points)?;
    let bar = PyTuple::new(py, b.bar)?;
    let off = PyTuple::new(py, b.off)?;
    PyTuple::new(
        py,
        [
            pts.into_any(),
            bar.into_any(),
            off.into_any(),
            b.turn.into_pyobject(py)?.into_any(),
        ],
    )
}

fn play_moves_to_py<'py>(py: Python<'py>, play: &Play) -> PyResult<Bound<'py, PyTuple>> {
    let n = (play.num_moves.max(0) as usize).min(play.moves.len());
    PyTuple::new(py, play.moves[..n].iter().map(|m| (m.src, m.dst)))
}

fn scored_move_to_py<'py>(py: Python<'py>, m: &ScoredMove) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("index", m.index)?;
    d.set_item("moves", play_moves_to_py(py, &m.play)?)?;
    d.set_item("state", board_to_py(py, &m.play.resulting_state)?)?;
    d.set_item("score", m.score)?;
    d.set_item("secondary", m.secondary)?;
    d.set_item("evaluated", m.evaluated)?;
    Ok(d)
}

fn cube_eval_to_py<'py>(py: Python<'py>, ev: &CubeEval) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("plies", ev.plies)?;
    d.set_item("v_no_double", ev.v_no_double)?;
    d.set_item("v_double_take", ev.v_double_take)?;
    d.set_item("v_double_pass", ev.v_double_pass)?;
    d.set_item("should_double", ev.should_double)?;
    d.set_item("should_take", ev.should_take)?;
    d.set_item("decision", cube_decision_name(ev.decision))?;
    Ok(d)
}

fn depth_update_to_py<'py>(py: Python<'py>, upd: &DepthUpdate) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("depth", upd.depth)?;
    let moves = PyList::empty(py);
    for m in &upd.moves {
        moves.append(scored_move_to_py(py, m)?)?;
    }
    d.set_item("moves", moves)?;
    d.set_item("cube", upd.cube.map(cube_decision_name))?;
    Ok(d)
}

fn match_scored_move_to_py<'py>(
    py: Python<'py>,
    m: &MatchScoredMove,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("index", m.index)?;
    d.set_item("moves", play_moves_to_py(py, &m.play)?)?;
    d.set_item("state", board_to_py(py, &m.state)?)?;
    d.set_item("mwc", m.mwc)?;
    d.set_item("equity", m.equity)?;
    match m.probs5 {
        Some(p) => d.set_item("probs5", PyList::new(py, p)?)?,
        None => d.set_item("probs5", py.None())?,
    }
    d.set_item("depth", m.depth)?;
    Ok(d)
}

fn match_cube_decision_to_py<'py>(
    py: Python<'py>,
    c: &MatchCubeDecision,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("offer_double", c.offer_double)?;
    d.set_item("take", c.take)?;
    d.set_item("v_nd_mwc", c.v_nd_mwc)?;
    d.set_item("v_dt_mwc", c.v_dt_mwc)?;
    d.set_item("v_dp_mwc", c.v_dp_mwc)?;
    d.set_item("depth", c.depth)?;
    Ok(d)
}

fn match_depth_update_to_py<'py>(
    py: Python<'py>,
    upd: &MatchDepthUpdate,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("depth", upd.depth)?;
    let moves = PyList::empty(py);
    for m in &upd.moves {
        moves.append(match_scored_move_to_py(py, m)?)?;
    }
    d.set_item("moves", moves)?;
    match &upd.cube {
        Some(c) => d.set_item("cube", match_cube_decision_to_py(py, c)?)?,
        None => d.set_item("cube", py.None())?,
    }
    Ok(d)
}

fn rollout_stats_to_py<'py>(
    py: Python<'py>,
    st: &CandidateRolloutStats,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("trials", st.trials)?;
    d.set_item("mean", st.mean)?;
    d.set_item("std_err", st.std_err)?;
    d.set_item("raw_mean", st.raw_mean)?;
    d.set_item("raw_std_err", st.raw_std_err)?;
    d.set_item("vr_factor", st.vr_factor)?;
    d.set_item("diff_vs_best", st.diff_vs_best)?;
    d.set_item("diff_std_err", st.diff_std_err)?;
    d.set_item("probs5_mean", PyList::new(py, st.probs5_mean)?)?;
    d.set_item("mean_plies", st.mean_plies)?;
    Ok(d)
}

fn rollout_candidate_to_py<'py>(
    py: Python<'py>,
    c: &RolloutCandidateResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("index", c.index)?;
    d.set_item("moves", play_moves_to_py(py, &c.play)?)?;
    d.set_item("state", board_to_py(py, &c.state)?)?;
    d.set_item("stats", rollout_stats_to_py(py, &c.stats)?)?;
    Ok(d)
}

fn rollout_progress_to_py<'py>(
    py: Python<'py>,
    p: &RolloutProgress,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("completed_trials", p.completed_trials)?;
    d.set_item("target_trials", p.target_trials)?;
    let cands = PyList::empty(py);
    for c in &p.candidates {
        cands.append(rollout_candidate_to_py(py, c)?)?;
    }
    d.set_item("candidates", cands)?;
    Ok(d)
}

fn rollout_result_to_py<'py>(py: Python<'py>, r: &RolloutResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("completed_trials", r.completed_trials)?;
    d.set_item("cancelled", r.cancelled)?;
    let cands = PyList::empty(py);
    for c in &r.candidates {
        cands.append(rollout_candidate_to_py(py, c)?)?;
    }
    d.set_item("candidates", cands)?;
    Ok(d)
}

fn cube_rollout_progress_to_py<'py>(
    py: Python<'py>,
    p: &CubeRolloutProgress,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("completed_trials", p.completed_trials)?;
    d.set_item("target_trials", p.target_trials)?;
    d.set_item("no_double", rollout_stats_to_py(py, &p.no_double)?)?;
    d.set_item("double_take", rollout_stats_to_py(py, &p.double_take)?)?;
    d.set_item("drop_value", p.drop_value)?;
    d.set_item("offer_double", p.offer_double)?;
    d.set_item("take", p.take)?;
    Ok(d)
}

fn cube_rollout_result_to_py<'py>(
    py: Python<'py>,
    r: &CubeRolloutResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("completed_trials", r.completed_trials)?;
    d.set_item("cancelled", r.cancelled)?;
    d.set_item("no_double", rollout_stats_to_py(py, &r.no_double)?)?;
    d.set_item("double_take", rollout_stats_to_py(py, &r.double_take)?)?;
    d.set_item("drop_value", r.drop_value)?;
    d.set_item("offer_double", r.offer_double)?;
    d.set_item("take", r.take)?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn build_rollout_config(
    preset: Option<&str>,
    trials: Option<u32>,
    batch_size: Option<u32>,
    truncate_plies: Option<i32>,
    vr_plies: Option<u16>,
    playout_plies: Option<u8>,
    stratified: Option<bool>,
    seed: Option<u64>,
    threads: Option<usize>,
) -> PyResult<RolloutConfig> {
    let mut cfg = match preset {
        Some(name) => RolloutConfig::from_preset(parse_rollout_preset(name)?),
        None => RolloutConfig::default(),
    };
    if let Some(v) = trials {
        cfg.trials = v;
    }
    if let Some(v) = batch_size {
        cfg.batch_size = v;
    }
    if let Some(v) = truncate_plies {
        if v < 0 {
            return Err(PyValueError::new_err(format!(
                "truncate_plies must be >= 0 (0 = full game), got {v}"
            )));
        }
        cfg.truncate_plies = if v == 0 {
            None
        } else {
            Some(u16::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("truncate_plies out of u16 range: {v}"))
            })?)
        };
    }
    if let Some(v) = vr_plies {
        cfg.vr_plies = v;
    }
    if let Some(v) = playout_plies {
        cfg.playout_plies = v;
    }
    if let Some(v) = stratified {
        cfg.stratified = v;
    }
    if let Some(v) = seed {
        cfg.seed = v;
    }
    if let Some(v) = threads {
        cfg.threads = v.max(1);
    }
    cfg.validate().map_err(search_err_to_py)?;
    Ok(cfg)
}

// ── RustEngine PyO3 class ───────────────────────────────────────────────────

const MAX_SCRATCH_POOL: usize = 16;

/// PyO3 wrapper around `puretd_search::Engine`.
#[pyclass(module = "puretd_rs._puretd_rs")]
struct RustEngine {
    inner: Mutex<Option<Arc<Engine>>>,
    scratch_pool: Mutex<Vec<SearchScratch>>,
    describe_str: String,
    mode_str: &'static str,
    output_mode_str: &'static str,
    cubeful: bool,
    threads_count: usize,
    cache_mib: usize,
    preset_name: Option<String>,
}

impl RustEngine {
    fn engine_arc(&self) -> PyResult<Arc<Engine>> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("RustEngine mutex poisoned"))?;
        guard
            .as_ref()
            .map(Arc::clone)
            .ok_or_else(|| PyRuntimeError::new_err("RustEngine is closed"))
    }

    fn take_scratch(&self, eng: &Engine) -> SearchScratch {
        if let Ok(mut guard) = self.scratch_pool.lock() {
            if let Some(sc) = guard.pop() {
                return sc;
            }
        }
        eng.new_scratch()
    }

    fn return_scratch(&self, sc: SearchScratch) {
        if let Ok(mut guard) = self.scratch_pool.lock() {
            if guard.len() < MAX_SCRATCH_POOL {
                guard.push(sc);
            }
        }
    }
}

#[pymethods]
impl RustEngine {
    /// Open a format-2 BGNV `.bin` model into a `puretd-search` engine.
    #[new]
    #[pyo3(signature = (
        model_path,
        *,
        janowski = false,
        bearoff_path = None,
        bearoff_hazard = true,
        prob5_bearoff = false,
        board_sanity = None,
        janowski_x = DEFAULT_JANOWSKI_X,
        cube_fold = true,
        fold_0ply = true,
        cube_levels_none = false,
        clamp_cubeful_leaves = false,
        parity_internal_fold = false,
        parity_select1_root = false,
        root_filter = None,
        level1_filter = None,
        twoply_k = None,
        preset = None,
        threads = None,
        cache_mb = DEFAULT_CACHE_MB,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model_path: &str,
        janowski: bool,
        bearoff_path: Option<&str>,
        bearoff_hazard: bool,
        prob5_bearoff: bool,
        board_sanity: Option<bool>,
        janowski_x: f64,
        cube_fold: bool,
        fold_0ply: bool,
        cube_levels_none: bool,
        clamp_cubeful_leaves: bool,
        parity_internal_fold: bool,
        parity_select1_root: bool,
        root_filter: Option<&Bound<'_, PyAny>>,
        level1_filter: Option<&Bound<'_, PyAny>>,
        twoply_k: Option<u8>,
        preset: Option<&str>,
        threads: Option<usize>,
        cache_mb: usize,
    ) -> PyResult<Self> {
        let model = Arc::new(
            Model::load(model_path)
                .map_err(SearchError::from)
                .map_err(search_err_to_py)?,
        );
        let mode = if janowski {
            if model.kind() != EngineKind::Prob5 {
                return Err(PyValueError::new_err(format!(
                    "open_janowski requires a Prob5 model, got {:?}",
                    model.kind()
                )));
            }
            EngineMode::Prob5Jan
        } else {
            EngineMode::from_model_kind(model.kind())
        };

        let mut cfg = SearchConfig::default_for_mode(mode);
        if let Some(p_name) = preset {
            let p = parse_analysis_preset(p_name)?;
            cfg.root_filter = p.root_filter();
            cfg.level1_filter = p.level1_filter();
            cfg.level2_filter = p.level2_filter();
        }
        if let Some(rf) = root_filter {
            cfg.root_filter = parse_move_filter(rf)?;
        }
        if let Some(k) = twoply_k {
            if k == 0 {
                return Err(PyValueError::new_err("twoply_k must be >= 1 when set"));
            }
            cfg.level1_filter = MoveFilter::top_k(k);
        }
        if let Some(l1) = level1_filter {
            cfg.level1_filter = parse_move_filter(l1)?;
        }
        if let Some(bs) = board_sanity {
            cfg.board_sanity = bs;
        }
        cfg.janowski_x = janowski_x;
        cfg.cube_fold = cube_fold;
        cfg.fold_0ply = fold_0ply;
        cfg.cube_levels = if cube_levels_none {
            CubeLevels::None
        } else {
            CubeLevels::Full
        };
        cfg.bearoff_hazard = bearoff_hazard;
        cfg.prob5_bearoff = prob5_bearoff;
        cfg.clamp_cubeful_leaves = clamp_cubeful_leaves;
        cfg.parity_internal_fold = parity_internal_fold;
        cfg.parity_select1_root = parity_select1_root;
        cfg.cache_mb = cache_mb;
        if let Some(t) = threads {
            cfg.threads = t.max(1);
        }

        let mut eng =
            Engine::from_model_with_config(model, mode, cfg).map_err(search_err_to_py)?;
        if let Some(bo_path) = bearoff_path {
            let store = load_shared_bearoff(bo_path)?;
            eng = eng.with_bearoff(store);
        }

        let arch = std::env::consts::ARCH;
        let simd = if cfg!(target_arch = "aarch64") {
            "sparse-neon"
        } else {
            "sparse-scalar"
        };
        let hidden: Vec<String> = eng
            .model()
            .hidden_sizes()
            .iter()
            .map(|x| x.to_string())
            .collect();
        let describe_str = format!(
            "puretd-search/{simd}({arch}) kind={} hidden=[{}] threads={} cache={}MiB{}",
            mode_name(mode),
            hidden.join(","),
            eng.threads(),
            eng.cache_mb(),
            if eng.bearoff().is_some() {
                " bearoff=on"
            } else {
                ""
            }
        );

        let threads_count = eng.threads();
        let cache_mib = eng.cache_mb();
        let mut pool_vec = Vec::with_capacity(4);
        pool_vec.push(eng.new_scratch());
        Ok(Self {
            inner: Mutex::new(Some(Arc::new(eng))),
            scratch_pool: Mutex::new(pool_vec),
            describe_str,
            mode_str: mode_name(mode),
            output_mode_str: output_mode_name(mode),
            cubeful: mode.is_cubeful(),
            threads_count,
            cache_mib,
            preset_name: preset.map(|s| s.to_string()),
        })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.mode_str
    }

    #[getter]
    fn output_mode(&self) -> &'static str {
        self.output_mode_str
    }

    #[getter]
    fn is_cubeful(&self) -> bool {
        self.cubeful
    }

    #[getter]
    fn threads(&self) -> usize {
        self.threads_count
    }

    #[getter]
    fn cache_mb(&self) -> usize {
        self.cache_mib
    }

    #[getter]
    fn describe(&self) -> &str {
        &self.describe_str
    }

    #[getter]
    fn preset(&self) -> Option<&str> {
        self.preset_name.as_deref()
    }

    #[getter]
    fn is_closed(&self) -> bool {
        self.inner.lock().map(|g| g.is_none()).unwrap_or(true)
    }

    /// Release the underlying Rust engine, transposition cache, and scratch memory.
    fn close(&self) -> PyResult<()> {
        if let Ok(mut guard) = self.inner.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.scratch_pool.lock() {
            guard.clear();
        }
        Ok(())
    }

    fn clear_cache(&self) -> PyResult<()> {
        let eng = self.engine_arc()?;
        eng.clear_cache();
        Ok(())
    }

    fn cache_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let eng = self.engine_arc()?;
        let st = eng.cache_stats();
        let d = PyDict::new(py);
        d.set_item("hits", st.hits)?;
        d.set_item("misses", st.misses)?;
        d.set_item("stores", st.stores)?;
        d.set_item("capacity_entries", st.capacity_entries)?;
        d.set_item("bytes", st.bytes)?;
        Ok(d)
    }

    /// 0-ply static evaluation from `board.turn`'s view.
    #[pyo3(signature = (board, cube = None, is_cube_action = false))]
    fn value(
        &self,
        py: Python<'_>,
        board: &Bound<'_, PyAny>,
        cube: Option<&Bound<'_, PyAny>>,
        is_cube_action: bool,
    ) -> PyResult<f64> {
        let b = extract_board(board)?;
        let c = extract_cube(cube)?;
        let eng = self.engine_arc()?;
        let mut sc = self.take_scratch(&eng);
        let res = py.allow_threads(|| eng.value(&b, c, is_cube_action, &mut sc));
        self.return_scratch(sc);
        res.map_err(search_err_to_py)
    }

    /// Batched 0-ply static evaluation releasing the GIL once and calling `Model::forward_batch`.
    ///
    /// Returns a list of `float32`-precision values matching `value()` to 0 ULP.
    #[pyo3(signature = (boards, cube = None, is_cube_action = false))]
    fn evaluate_batch(
        &self,
        py: Python<'_>,
        boards: &Bound<'_, PyAny>,
        cube: Option<&Bound<'_, PyAny>>,
        is_cube_action: bool,
    ) -> PyResult<Vec<f32>> {
        let iter = boards.try_iter()?;
        let mut parsed = Vec::with_capacity(boards.len().unwrap_or(0));
        for item in iter {
            parsed.push(extract_board(&item?)?);
        }
        let c = extract_cube(cube)?;
        let eng = self.engine_arc()?;
        let mut sc = self.take_scratch(&eng);
        let res = py.allow_threads(|| eng.value_batch(&parsed, c, is_cube_action, &mut sc));
        self.return_scratch(sc);
        res.map_err(search_err_to_py)
    }

    /// 0-ply `prob5` 5-vector and cubeless equity from `board.turn`'s view.
    fn value_prob5<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
    ) -> PyResult<(Bound<'py, PyList>, f32)> {
        let b = extract_board(board)?;
        let eng = self.engine_arc()?;
        let mut sc = self.take_scratch(&eng);
        let res = py.allow_threads(|| eng.value_prob5(&b, &mut sc));
        self.return_scratch(sc);
        let (probs, eq) = res.map_err(search_err_to_py)?;
        Ok((PyList::new(py, probs)?, eq))
    }

    /// 1-ply position evaluation from `board.turn`'s view.
    #[pyo3(signature = (board, cube = None))]
    fn value_1ply(
        &self,
        py: Python<'_>,
        board: &Bound<'_, PyAny>,
        cube: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let b = extract_board(board)?;
        let c = extract_cube(cube)?;
        let eng = self.engine_arc()?;
        let mut sc = self.take_scratch(&eng);
        let res = py.allow_threads(|| eng.value_1ply(&b, c, &mut sc));
        self.return_scratch(sc);
        res.map_err(search_err_to_py)
    }

    /// 21 mover-view money reference values (`(1,1)..(6,6)` in `DICE_PAIRS` order)
    /// computed from one expansion (for luck-adjusted `variance.py` runs).
    #[pyo3(signature = (board, cube = None))]
    fn dice_values<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
        cube: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let b = extract_board(board)?;
        let c = extract_cube(cube)?;
        let eng = self.engine_arc()?;
        let mut sc = self.take_scratch(&eng);
        let res = py.allow_threads(|| eng.dice_values(&b, c, &mut sc));
        self.return_scratch(sc);
        let vals = res.map_err(search_err_to_py)?;
        PyList::new(py, vals)
    }

    /// Best legal checker play for `(d1, d2)` at `plies` (`0..=2`), or `None` on a forced pass.
    ///
    /// Returns `(index, moves_tuple, next_board_tuple, score)`.
    #[pyo3(signature = (board, d1, d2, cube = None, plies = 0))]
    fn best_move<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
        d1: i32,
        d2: i32,
        cube: Option<&Bound<'_, PyAny>>,
        plies: u8,
    ) -> PyResult<Option<PyObject>> {
        let b = extract_board(board)?;
        let c = extract_cube(cube)?;
        let eng = self.engine_arc()?;
        let mut sc = self.take_scratch(&eng);
        let res = py.allow_threads(|| eng.best_move(&b, (d1, d2), c, plies, &mut sc));
        self.return_scratch(sc);
        py.check_signals()?;
        let Some(m) = res.map_err(search_err_to_py)? else {
            return Ok(None);
        };
        let tup = PyTuple::new(
            py,
            [
                m.index.into_pyobject(py)?.into_any(),
                play_moves_to_py(py, &m.play)?.into_any(),
                board_to_py(py, &m.play.resulting_state)?.into_any(),
                m.score.into_pyobject(py)?.into_any(),
            ],
        )?;
        Ok(Some(tup.into_any().unbind()))
    }

    /// Analyze legal checker plays in money/DMP mode (fixed depth or streaming preset).
    #[pyo3(signature = (board, d1, d2, cube = None, plies = 2, preset = None, on_depth = None))]
    #[allow(clippy::too_many_arguments)]
    fn analyze_moves<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
        d1: i32,
        d2: i32,
        cube: Option<&Bound<'_, PyAny>>,
        plies: u8,
        preset: Option<&str>,
        on_depth: Option<PyObject>,
    ) -> PyResult<Bound<'py, PyList>> {
        let b = extract_board(board)?;
        let c = extract_cube(cube)?;
        let eng = self.engine_arc()?;

        let moves = if let Some(preset_name) = preset {
            let p = parse_analysis_preset(preset_name)?;
            let cancel = CancelToken::new();
            let mut cb_err: Option<PyErr> = None;
            let res = py.allow_threads(|| {
                eng.analyze_moves_streaming(&b, (d1, d2), c, p, &cancel, |upd| {
                    Python::with_gil(|py| {
                        if let Err(e) = py.check_signals() {
                            cb_err = Some(e);
                            cancel.cancel();
                            return;
                        }
                        if let Some(ref cb) = on_depth {
                            match depth_update_to_py(py, &upd).and_then(|d| cb.call1(py, (d,))) {
                                Ok(_) => {}
                                Err(e) => {
                                    cb_err = Some(e);
                                    cancel.cancel();
                                }
                            }
                        }
                    });
                })
            });
            if let Some(e) = cb_err {
                return Err(e);
            }
            res.map_err(search_err_to_py)?
        } else {
            let cancel = CancelToken::new();
            let mut sc = self.take_scratch(&eng);
            let res = py.allow_threads(|| {
                eng.analyze_moves_cancellable(&b, (d1, d2), c, plies, &cancel, &mut sc)
            });
            self.return_scratch(sc);
            py.check_signals()?;
            res.map_err(search_err_to_py)?
        };

        let out = PyList::empty(py);
        for m in &moves {
            out.append(scored_move_to_py(py, m)?)?;
        }
        Ok(out)
    }

    /// Money-game double offer decision: returns `(should_double, cube_eval_dict)`.
    #[pyo3(signature = (board, cube, plies = 0))]
    fn offer_double<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
        cube: &Bound<'_, PyAny>,
        plies: u8,
    ) -> PyResult<(bool, Bound<'py, PyDict>)> {
        let b = extract_board(board)?;
        let c = extract_cube(Some(cube))?
            .ok_or_else(|| PyValueError::new_err("cube is required for offer_double"))?;
        let eng = self.engine_arc()?;
        let mut sc = self.take_scratch(&eng);
        let res = py.allow_threads(|| eng.offer_double(&b, c, plies, &mut sc));
        self.return_scratch(sc);
        py.check_signals()?;
        let (should_double, ev) = res.map_err(search_err_to_py)?;
        Ok((should_double, cube_eval_to_py(py, &ev)?))
    }

    /// Money-game take/pass response (`True` = take, `False` = drop).
    #[pyo3(signature = (board, cube, plies = 0, hint = None))]
    fn respond_to_double(
        &self,
        py: Python<'_>,
        board: &Bound<'_, PyAny>,
        cube: &Bound<'_, PyAny>,
        plies: u8,
        hint: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let b = extract_board(board)?;
        let c = extract_cube(Some(cube))?
            .ok_or_else(|| PyValueError::new_err("cube is required for respond_to_double"))?;
        let hint_eval = extract_cube_eval_hint(hint)?;
        let eng = self.engine_arc()?;
        let mut sc = self.take_scratch(&eng);
        let res =
            py.allow_threads(|| eng.respond_to_double(&b, c, plies, hint_eval.as_ref(), &mut sc));
        self.return_scratch(sc);
        py.check_signals()?;
        res.map_err(search_err_to_py)
    }

    /// Full money-game cube analysis (fixed depth or streaming preset).
    #[pyo3(signature = (board, cube, plies = 2, preset = None, on_depth = None))]
    fn analyze_cube<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
        cube: &Bound<'_, PyAny>,
        plies: u8,
        preset: Option<&str>,
        on_depth: Option<PyObject>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = extract_board(board)?;
        let c = extract_cube(Some(cube))?
            .ok_or_else(|| PyValueError::new_err("cube is required for analyze_cube"))?;
        let eng = self.engine_arc()?;

        let ev = if let Some(preset_name) = preset {
            let p = parse_analysis_preset(preset_name)?;
            let cancel = CancelToken::new();
            let mut cb_err: Option<PyErr> = None;
            let res = py.allow_threads(|| {
                eng.analyze_cube_streaming(&b, c, p, &cancel, |upd| {
                    Python::with_gil(|py| {
                        if let Err(e) = py.check_signals() {
                            cb_err = Some(e);
                            cancel.cancel();
                            return;
                        }
                        if let Some(ref cb) = on_depth {
                            match depth_update_to_py(py, &upd).and_then(|d| cb.call1(py, (d,))) {
                                Ok(_) => {}
                                Err(e) => {
                                    cb_err = Some(e);
                                    cancel.cancel();
                                }
                            }
                        }
                    });
                })
            });
            if let Some(e) = cb_err {
                return Err(e);
            }
            res.map_err(search_err_to_py)?
        } else {
            let cancel = CancelToken::new();
            let mut sc = self.take_scratch(&eng);
            let res =
                py.allow_threads(|| eng.analyze_cube_cancellable(&b, c, plies, &cancel, &mut sc));
            self.return_scratch(sc);
            py.check_signals()?;
            res.map_err(search_err_to_py)?
        };
        cube_eval_to_py(py, &ev)
    }

    /// Match-play checker analysis (`prob5` + MET + Janowski).
    #[pyo3(signature = (board, d1, d2, match_ctx, plies = 2, preset = None, on_depth = None))]
    #[allow(clippy::too_many_arguments)]
    fn analyze_match_moves<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
        d1: i32,
        d2: i32,
        match_ctx: &Bound<'_, PyAny>,
        plies: u8,
        preset: Option<&str>,
        on_depth: Option<PyObject>,
    ) -> PyResult<Bound<'py, PyList>> {
        let b = extract_board(board)?;
        let ctx = extract_match_ctx(match_ctx)?;
        let eng = self.engine_arc()?;

        let moves = if let Some(preset_name) = preset {
            let p = parse_analysis_preset(preset_name)?;
            let cancel = CancelToken::new();
            let mut cb_err: Option<PyErr> = None;
            let res = py.allow_threads(|| {
                eng.analyze_match_moves_streaming(&b, (d1, d2), ctx, p, &cancel, |upd| {
                    Python::with_gil(|py| {
                        if let Err(e) = py.check_signals() {
                            cb_err = Some(e);
                            cancel.cancel();
                            return;
                        }
                        if let Some(ref cb) = on_depth {
                            match match_depth_update_to_py(py, &upd)
                                .and_then(|d| cb.call1(py, (d,)))
                            {
                                Ok(_) => {}
                                Err(e) => {
                                    cb_err = Some(e);
                                    cancel.cancel();
                                }
                            }
                        }
                    });
                })
            });
            if let Some(e) = cb_err {
                return Err(e);
            }
            res.map_err(search_err_to_py)?
        } else {
            let res =
                py.allow_threads(|| eng.analyze_match_moves_at_depth(&b, (d1, d2), ctx, plies));
            py.check_signals()?;
            res.map_err(search_err_to_py)?
        };

        let out = PyList::empty(py);
        for m in &moves {
            out.append(match_scored_move_to_py(py, m)?)?;
        }
        Ok(out)
    }

    /// Match-play cube analysis (`prob5` + MET + Janowski).
    #[pyo3(signature = (board, match_ctx, plies = 2, preset = None, on_depth = None))]
    fn analyze_match_cube<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
        match_ctx: &Bound<'_, PyAny>,
        plies: u8,
        preset: Option<&str>,
        on_depth: Option<PyObject>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = extract_board(board)?;
        let ctx = extract_match_ctx(match_ctx)?;
        let eng = self.engine_arc()?;

        let dec = if let Some(preset_name) = preset {
            let p = parse_analysis_preset(preset_name)?;
            let cancel = CancelToken::new();
            let mut cb_err: Option<PyErr> = None;
            let res = py.allow_threads(|| {
                eng.analyze_match_cube_streaming(&b, ctx, p, &cancel, |upd| {
                    Python::with_gil(|py| {
                        if let Err(e) = py.check_signals() {
                            cb_err = Some(e);
                            cancel.cancel();
                            return;
                        }
                        if let Some(ref cb) = on_depth {
                            match match_depth_update_to_py(py, &upd)
                                .and_then(|d| cb.call1(py, (d,)))
                            {
                                Ok(_) => {}
                                Err(e) => {
                                    cb_err = Some(e);
                                    cancel.cancel();
                                }
                            }
                        }
                    });
                })
            });
            if let Some(e) = cb_err {
                return Err(e);
            }
            res.map_err(search_err_to_py)?
        } else {
            let res = py.allow_threads(|| eng.analyze_match_cube_at_depth(&b, ctx, plies));
            py.check_signals()?;
            res.map_err(search_err_to_py)?
        };
        match_cube_decision_to_py(py, &dec)
    }

    /// Truncated cubeful VR rollout over top checker candidates (money/DMP).
    #[pyo3(signature = (
        board,
        d1,
        d2,
        cube = None,
        *,
        top_k = 5,
        screen_plies = 1,
        preset = "std",
        trials = None,
        batch_size = None,
        truncate_plies = None,
        vr_plies = None,
        playout_plies = None,
        stratified = None,
        seed = None,
        threads = None,
        on_progress = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn rollout_moves<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
        d1: i32,
        d2: i32,
        cube: Option<&Bound<'_, PyAny>>,
        top_k: usize,
        screen_plies: u8,
        preset: Option<&str>,
        trials: Option<u32>,
        batch_size: Option<u32>,
        truncate_plies: Option<i32>,
        vr_plies: Option<u16>,
        playout_plies: Option<u8>,
        stratified: Option<bool>,
        seed: Option<u64>,
        threads: Option<usize>,
        on_progress: Option<PyObject>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = extract_board(board)?;
        let c = extract_cube(cube)?;
        let cfg = build_rollout_config(
            preset,
            trials,
            batch_size,
            truncate_plies,
            vr_plies,
            playout_plies,
            stratified,
            seed,
            threads,
        )?;
        let eng = self.engine_arc()?;
        let cancel = CancelToken::new();
        let mut cb_err: Option<PyErr> = None;
        let mut sc = self.take_scratch(&eng);
        let res = py.allow_threads(|| {
            let scored =
                eng.analyze_moves_cancellable(&b, (d1, d2), c, screen_plies, &cancel, &mut sc)?;
            let cands: Vec<Play> = scored
                .into_iter()
                .take(top_k.max(1))
                .map(|m| m.play)
                .collect();
            eng.rollout_moves(&b, c, &cands, &cfg, &cancel, |prog| {
                Python::with_gil(|py| {
                    if let Err(e) = py.check_signals() {
                        cb_err = Some(e);
                        cancel.cancel();
                        return;
                    }
                    if let Some(ref cb) = on_progress {
                        match rollout_progress_to_py(py, prog).and_then(|d| cb.call1(py, (d,))) {
                            Ok(_) => {}
                            Err(e) => {
                                cb_err = Some(e);
                                cancel.cancel();
                            }
                        }
                    }
                });
            })
        });
        self.return_scratch(sc);
        if let Some(e) = cb_err {
            return Err(e);
        }
        let r = res.map_err(search_err_to_py)?;
        rollout_result_to_py(py, &r)
    }

    /// Truncated cubeful VR cube rollout (money).
    #[pyo3(signature = (
        board,
        cube,
        *,
        preset = "std",
        trials = None,
        batch_size = None,
        truncate_plies = None,
        vr_plies = None,
        playout_plies = None,
        stratified = None,
        seed = None,
        threads = None,
        on_progress = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn rollout_cube<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
        cube: &Bound<'_, PyAny>,
        preset: Option<&str>,
        trials: Option<u32>,
        batch_size: Option<u32>,
        truncate_plies: Option<i32>,
        vr_plies: Option<u16>,
        playout_plies: Option<u8>,
        stratified: Option<bool>,
        seed: Option<u64>,
        threads: Option<usize>,
        on_progress: Option<PyObject>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = extract_board(board)?;
        let c = extract_cube(Some(cube))?
            .ok_or_else(|| PyValueError::new_err("cube is required for rollout_cube"))?;
        let cfg = build_rollout_config(
            preset,
            trials,
            batch_size,
            truncate_plies,
            vr_plies,
            playout_plies,
            stratified,
            seed,
            threads,
        )?;
        let eng = self.engine_arc()?;
        let cancel = CancelToken::new();
        let mut cb_err: Option<PyErr> = None;
        let res = py.allow_threads(|| {
            eng.rollout_cube(&b, c, &cfg, &cancel, |prog| {
                Python::with_gil(|py| {
                    if let Err(e) = py.check_signals() {
                        cb_err = Some(e);
                        cancel.cancel();
                        return;
                    }
                    if let Some(ref cb) = on_progress {
                        match cube_rollout_progress_to_py(py, prog).and_then(|d| cb.call1(py, (d,)))
                        {
                            Ok(_) => {}
                            Err(e) => {
                                cb_err = Some(e);
                                cancel.cancel();
                            }
                        }
                    }
                });
            })
        });
        if let Some(e) = cb_err {
            return Err(e);
        }
        let r = res.map_err(search_err_to_py)?;
        cube_rollout_result_to_py(py, &r)
    }

    /// Truncated cubeful VR rollout over top checker candidates (match play).
    #[pyo3(signature = (
        board,
        d1,
        d2,
        match_ctx,
        *,
        top_k = 5,
        screen_plies = 1,
        preset = "std",
        trials = None,
        batch_size = None,
        truncate_plies = None,
        vr_plies = None,
        playout_plies = None,
        stratified = None,
        seed = None,
        threads = None,
        on_progress = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn rollout_match_moves<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
        d1: i32,
        d2: i32,
        match_ctx: &Bound<'_, PyAny>,
        top_k: usize,
        screen_plies: u8,
        preset: Option<&str>,
        trials: Option<u32>,
        batch_size: Option<u32>,
        truncate_plies: Option<i32>,
        vr_plies: Option<u16>,
        playout_plies: Option<u8>,
        stratified: Option<bool>,
        seed: Option<u64>,
        threads: Option<usize>,
        on_progress: Option<PyObject>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = extract_board(board)?;
        let ctx = extract_match_ctx(match_ctx)?;
        let cfg = build_rollout_config(
            preset,
            trials,
            batch_size,
            truncate_plies,
            vr_plies,
            playout_plies,
            stratified,
            seed,
            threads,
        )?;
        let eng = self.engine_arc()?;
        let cancel = CancelToken::new();
        let mut cb_err: Option<PyErr> = None;
        let res = py.allow_threads(|| {
            let scored = eng.analyze_match_moves_at_depth(&b, (d1, d2), ctx, screen_plies)?;
            let cands: Vec<Play> = scored
                .into_iter()
                .take(top_k.max(1))
                .map(|m| m.play)
                .collect();
            eng.rollout_match_moves(&b, ctx, &cands, &cfg, &cancel, |prog| {
                Python::with_gil(|py| {
                    if let Err(e) = py.check_signals() {
                        cb_err = Some(e);
                        cancel.cancel();
                        return;
                    }
                    if let Some(ref cb) = on_progress {
                        match rollout_progress_to_py(py, prog).and_then(|d| cb.call1(py, (d,))) {
                            Ok(_) => {}
                            Err(e) => {
                                cb_err = Some(e);
                                cancel.cancel();
                            }
                        }
                    }
                });
            })
        });
        if let Some(e) = cb_err {
            return Err(e);
        }
        let r = res.map_err(search_err_to_py)?;
        rollout_result_to_py(py, &r)
    }

    /// Truncated cubeful VR cube rollout (match play).
    #[pyo3(signature = (
        board,
        match_ctx,
        *,
        preset = "std",
        trials = None,
        batch_size = None,
        truncate_plies = None,
        vr_plies = None,
        playout_plies = None,
        stratified = None,
        seed = None,
        threads = None,
        on_progress = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn rollout_match_cube<'py>(
        &self,
        py: Python<'py>,
        board: &Bound<'_, PyAny>,
        match_ctx: &Bound<'_, PyAny>,
        preset: Option<&str>,
        trials: Option<u32>,
        batch_size: Option<u32>,
        truncate_plies: Option<i32>,
        vr_plies: Option<u16>,
        playout_plies: Option<u8>,
        stratified: Option<bool>,
        seed: Option<u64>,
        threads: Option<usize>,
        on_progress: Option<PyObject>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let b = extract_board(board)?;
        let ctx = extract_match_ctx(match_ctx)?;
        let cfg = build_rollout_config(
            preset,
            trials,
            batch_size,
            truncate_plies,
            vr_plies,
            playout_plies,
            stratified,
            seed,
            threads,
        )?;
        let eng = self.engine_arc()?;
        let cancel = CancelToken::new();
        let mut cb_err: Option<PyErr> = None;
        let res = py.allow_threads(|| {
            eng.rollout_match_cube(&b, ctx, &cfg, &cancel, |prog| {
                Python::with_gil(|py| {
                    if let Err(e) = py.check_signals() {
                        cb_err = Some(e);
                        cancel.cancel();
                        return;
                    }
                    if let Some(ref cb) = on_progress {
                        match cube_rollout_progress_to_py(py, prog).and_then(|d| cb.call1(py, (d,)))
                        {
                            Ok(_) => {}
                            Err(e) => {
                                cb_err = Some(e);
                                cancel.cancel();
                            }
                        }
                    }
                });
            })
        });
        if let Some(e) = cb_err {
            return Err(e);
        }
        let r = res.map_err(search_err_to_py)?;
        cube_rollout_result_to_py(py, &r)
    }

    fn __repr__(&self) -> String {
        format!("<RustEngine {}>", self.describe_str)
    }
}

/// Play a batch of paired-dice VR games natively in Rust (GIL released once,
/// sharing `Arc<Model>` across threads with 0-ULP deterministic pair ordering).
#[pyfunction]
#[pyo3(signature = (
    side1,
    side2,
    reference,
    pair_seeds,
    *,
    cubeful = false,
    jacoby = true,
    plies1 = 0,
    plies2 = 0,
    every = 1,
    single_pass = true,
    threads = 1,
    cube_cap = None,
    pair_start = 0,
))]
#[allow(clippy::too_many_arguments)]
fn play_batch_vr<'py>(
    py: Python<'py>,
    side1: &RustEngine,
    side2: &RustEngine,
    reference: Option<&RustEngine>,
    pair_seeds: Vec<u64>,
    cubeful: bool,
    jacoby: bool,
    plies1: u8,
    plies2: u8,
    every: u32,
    single_pass: bool,
    threads: usize,
    cube_cap: Option<u32>,
    pair_start: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let e1 = side1.engine_arc()?;
    let e2 = side2.engine_arc()?;
    let e_ref = match reference {
        Some(r) => Some(r.engine_arc()?),
        None => None,
    };
    let cfg = VrBatchConfig {
        cubeful,
        jacoby,
        plies_side1: plies1,
        plies_side2: plies2,
        every,
        single_pass,
        threads,
        cube_cap,
        pair_start,
    };
    let cancel = CancelToken::new();
    let pairs = py
        .allow_threads(|| {
            puretd_search::play_batch_vr(
                &e1,
                &e2,
                e_ref.as_deref(),
                &pair_seeds,
                &cfg,
                Some(&cancel),
            )
        })
        .map_err(search_err_to_py)?;
    py.check_signals()?;

    let d = PyDict::new(py);
    d.set_item("raw", PyList::new(py, pairs.iter().map(|p| p.raw))?)?;
    d.set_item("luck", PyList::new(py, pairs.iter().map(|p| p.luck))?)?;
    d.set_item("turns", PyList::new(py, pairs.iter().map(|p| p.turns))?)?;
    d.set_item(
        "corrected",
        PyList::new(py, pairs.iter().map(|p| p.corrected))?,
    )?;
    d.set_item(
        "cube_value",
        PyList::new(py, pairs.iter().map(|p| p.cube_value))?,
    )?;
    d.set_item(
        "ended_by_drop",
        PyList::new(py, pairs.iter().map(|p| p.ended_by_drop))?,
    )?;
    d.set_item("seconds", PyList::new(py, pairs.iter().map(|p| p.seconds))?)?;
    d.set_item(
        "cpu_seconds",
        PyList::new(py, pairs.iter().map(|p| p.cpu_seconds))?,
    )?;
    Ok(d)
}

/// Default Apple Silicon P-core thread count used by `puretd-search`.
#[pyfunction]
fn default_pcore_threads() -> usize {
    puretd_search::default_pcore_threads()
}

/// Default total core count (P + E) used by `puretd-search` rollouts.
#[pyfunction]
fn default_all_core_threads() -> usize {
    puretd_search::default_all_core_threads()
}

/// PureTD PyO3 native extension module.
#[pymodule]
fn _puretd_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustEngine>()?;
    m.add_function(wrap_pyfunction!(play_batch_vr, m)?)?;
    m.add_function(wrap_pyfunction!(default_pcore_threads, m)?)?;
    m.add_function(wrap_pyfunction!(default_all_core_threads, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
