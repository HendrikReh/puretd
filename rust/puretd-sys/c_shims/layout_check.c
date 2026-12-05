/*
 * layout_check.c -- Compile-time C ABI sizeof/alignof/offsetof inspector.
 *
 * Used by puretd-sys unit tests to verify that Rust's manual #[repr(C)]
 * definitions match the C headers (bg_engine.h, nn_eval.h, puretd.h)
 * byte-for-byte without requiring bindgen.
 */

#include <stdalign.h>
#include <stddef.h>

#include "bg_engine.h"
#include "nn_eval.h"
#include "puretd.h"

typedef struct {
    size_t board_state_size;
    size_t board_state_align;
    size_t board_state_off_points;
    size_t board_state_off_bar;
    size_t board_state_off_off;
    size_t board_state_off_turn;

    size_t move_size;
    size_t move_align;
    size_t move_off_src;
    size_t move_off_dst;

    size_t play_size;
    size_t play_align;
    size_t play_off_moves;
    size_t play_off_num_moves;
    size_t play_off_resulting_state;

    size_t nn_model_size;
    size_t nn_model_align;
    size_t nn_model_off_format_version;
    size_t nn_model_off_encoder_name;
    size_t nn_model_off_num_hidden;
    size_t nn_model_off_input_size;
    size_t nn_model_off_activation;
    size_t nn_model_off_output_mode;
    size_t nn_model_off_prob5_board_sanity;
    size_t nn_model_off_hidden_sizes;
    size_t nn_model_off_weight;
    size_t nn_model_off_bias;
    size_t nn_model_off_layer_in;
    size_t nn_model_off_layer_out;
    size_t nn_model_off_buf_a;
    size_t nn_model_off_buf_b;

    size_t bgc_cube_size;
    size_t bgc_cube_align;
    size_t bgc_cube_eval_size;
    size_t bgc_cube_eval_align;
    size_t bgc_search_size;
    size_t bgc_search_align;
    size_t bgc_jan_opts_size;
    size_t bgc_jan_opts_align;
    size_t bgc_encoder_info_size;
    size_t bgc_encoder_info_align;
} PuretdSysLayoutInfo;

void puretd_sys_get_layout_info(PuretdSysLayoutInfo *out) {
    out->board_state_size = sizeof(BoardState);
    out->board_state_align = alignof(BoardState);
    out->board_state_off_points = offsetof(BoardState, points);
    out->board_state_off_bar = offsetof(BoardState, bar);
    out->board_state_off_off = offsetof(BoardState, off);
    out->board_state_off_turn = offsetof(BoardState, turn);

    out->move_size = sizeof(Move);
    out->move_align = alignof(Move);
    out->move_off_src = offsetof(Move, src);
    out->move_off_dst = offsetof(Move, dst);

    out->play_size = sizeof(Play);
    out->play_align = alignof(Play);
    out->play_off_moves = offsetof(Play, moves);
    out->play_off_num_moves = offsetof(Play, num_moves);
    out->play_off_resulting_state = offsetof(Play, resulting_state);

    out->nn_model_size = sizeof(NNModel);
    out->nn_model_align = alignof(NNModel);
    out->nn_model_off_format_version = offsetof(NNModel, format_version);
    out->nn_model_off_encoder_name = offsetof(NNModel, encoder_name);
    out->nn_model_off_num_hidden = offsetof(NNModel, num_hidden);
    out->nn_model_off_input_size = offsetof(NNModel, input_size);
    out->nn_model_off_activation = offsetof(NNModel, activation);
    out->nn_model_off_output_mode = offsetof(NNModel, output_mode);
    out->nn_model_off_prob5_board_sanity = offsetof(NNModel, prob5_board_sanity);
    out->nn_model_off_hidden_sizes = offsetof(NNModel, hidden_sizes);
    out->nn_model_off_weight = offsetof(NNModel, weight);
    out->nn_model_off_bias = offsetof(NNModel, bias);
    out->nn_model_off_layer_in = offsetof(NNModel, layer_in);
    out->nn_model_off_layer_out = offsetof(NNModel, layer_out);
    out->nn_model_off_buf_a = offsetof(NNModel, buf_a);
    out->nn_model_off_buf_b = offsetof(NNModel, buf_b);

    out->bgc_cube_size = sizeof(bgc_cube);
    out->bgc_cube_align = alignof(bgc_cube);
    out->bgc_cube_eval_size = sizeof(bgc_cube_eval);
    out->bgc_cube_eval_align = alignof(bgc_cube_eval);
    out->bgc_search_size = sizeof(bgc_search);
    out->bgc_search_align = alignof(bgc_search);
    out->bgc_jan_opts_size = sizeof(bgc_jan_opts);
    out->bgc_jan_opts_align = alignof(bgc_jan_opts);
    out->bgc_encoder_info_size = sizeof(bgc_encoder_info);
    out->bgc_encoder_info_align = alignof(bgc_encoder_info);
}
