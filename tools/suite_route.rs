// SPDX-License-Identifier: MPL-2.0
//! Compile beside the frozen NeonDojo board.rs and routing.rs for offline replay.
#![allow(dead_code)]

mod board;
mod routing;

pub enum EngineError {
    InvalidBoard(String),
}

#[unsafe(no_mangle)]
pub extern "C" fn suite_slot(board: &board::Board) -> usize {
    routing::RoutingManifest::stage11_phased().select(board)
}
