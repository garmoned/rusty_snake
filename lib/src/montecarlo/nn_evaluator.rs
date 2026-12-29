use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use candle_core::error;
use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::conv2d;
use candle_nn::linear;
use candle_nn::AdamW;
use candle_nn::Conv2d;
use candle_nn::Conv2dConfig;
use candle_nn::Linear;
use candle_nn::Module;
use candle_nn::Optimizer;
use candle_nn::ParamsAdamW;
use candle_nn::VarBuilder;
use candle_nn::VarMap;
use rand::seq::SliceRandom;
use rand::{thread_rng, Rng};

use crate::learning::simulation::Dir;
use crate::learning::simulation::MoveLog;
use crate::models::Board;
use crate::models::Coord;
use crate::montecarlo::evaulator::Evaluator;
use crate::montecarlo::evaulator::MovePolicy;
use crate::utils;

// 11x11 board (coords 0..=10) plus 1-cell walls on each side (-1 and 11) => 13x13.
pub const BOARD_SIZE: usize = 13;
pub const NUM_CHANNELS: usize = 14;
const PLANE_SIZE: usize = BOARD_SIZE * BOARD_SIZE;
const SCALAR_DIM: usize = 9;
const HEAD_MASK_SLOTS: usize = 6;

const CH_MY_BODY: usize = 0;
const CH_MY_HEAD: usize = 1;
const CH_MY_DECAY: usize = 2;
const CH_ENEMY_BODY: usize = 3;
const CH_ENEMY_HEAD: usize = 4;
const CH_ENEMY_DECAY: usize = 5;
const CH_FOOD: usize = 6;
pub const CH_WALL: usize = 7;
const CH_H2H: usize = 8;
const CH_MY_HEALTH: usize = 9;
const CH_LEN_DIFF: usize = 10;
const CH_MY_DIST: usize = 11;
const CH_ENEMY_DIST: usize = 12;
const CH_VORONOI: usize = 13;

const RES_CHANNELS: usize = 32;
const NUM_RES_BLOCKS: usize = 2;

fn shift_coord(coord: &Coord) -> Option<(usize, usize)> {
    let x = coord.x + 1;
    let y = coord.y + 1;
    if x >= 0 && y >= 0 && (x as usize) < BOARD_SIZE && (y as usize) < BOARD_SIZE
    {
        Some((x as usize, y as usize))
    } else {
        None
    }
}

/// Applies one of the 8 dihedral symmetries of the square grid (0..8):
/// `sym & 3` = number of 90-degree CCW rotations; `(sym & 4) != 0` = horizontal flip.
fn transform_grid_coord(gx: usize, gy: usize, sym: usize) -> (usize, usize) {
    let n = BOARD_SIZE - 1;
    let mut x = gx;
    let mut y = gy;
    for _ in 0..(sym & 3) {
        let nx = n - y;
        let ny = x;
        x = nx;
        y = ny;
    }
    if (sym & 4) != 0 {
        x = n - x;
    }
    (x, y)
}

/// Transforms `[UP, DOWN, LEFT, RIGHT]` policy probabilities under symmetry `sym` (0..8).
fn transform_policy_probs(mut probs: [f32; 4], sym: usize) -> [f32; 4] {
    for _ in 0..(sym & 3) {
        // 90-degree CCW: UP -> LEFT, LEFT -> DOWN, DOWN -> RIGHT, RIGHT -> UP.
        let prev = probs;
        probs[utils::LEFT_IDX] = prev[utils::UP_IDX];
        probs[utils::DOWN_IDX] = prev[utils::LEFT_IDX];
        probs[utils::RIGHT_IDX] = prev[utils::DOWN_IDX];
        probs[utils::UP_IDX] = prev[utils::RIGHT_IDX];
    }
    if (sym & 4) != 0 {
        probs.swap(utils::LEFT_IDX, utils::RIGHT_IDX);
    }
    probs
}

/// Computes shortest-path BFS distances on the playable interior (1..max_x, 1..max_y)
/// from one or more starting heads, treating non-tail live snake body segments as barriers.
fn bfs_distances(
    starts: &[(usize, usize)],
    blocked: &[bool; PLANE_SIZE],
    max_x: usize,
    max_y: usize,
) -> [u16; PLANE_SIZE] {
    let mut dist = [u16::MAX; PLANE_SIZE];
    let mut q = VecDeque::with_capacity(64);
    for &(sx, sy) in starts {
        if sx > 0 && sx < max_x && sy > 0 && sy < max_y {
            let idx = sy * BOARD_SIZE + sx;
            if dist[idx] == u16::MAX {
                dist[idx] = 0;
                q.push_back((sx, sy));
            }
        }
    }
    while let Some((cx, cy)) = q.pop_front() {
        let next_d = dist[cy * BOARD_SIZE + cx] + 1;
        let neighbors = [
            (cx, cy + 1),
            (cx, cy - 1),
            (cx - 1, cy),
            (cx + 1, cy),
        ];
        for (nx, ny) in neighbors {
            if nx == 0 || nx >= max_x || ny == 0 || ny >= max_y {
                continue;
            }
            let nidx = ny * BOARD_SIZE + nx;
            if !blocked[nidx] && dist[nidx] == u16::MAX {
                dist[nidx] = next_d;
                q.push_back((nx, ny));
            }
        }
    }
    dist
}

/// Encodes a single board from `perspective_snake_id`'s point of view directly into
/// pre-allocated grid (`[NUM_CHANNELS, 13, 13]`), scalar (`[SCALAR_DIM]`), and
/// local head-gathering mask (`[5, 169]`) slices, optionally transformed by
/// dihedral symmetry `sym` (`0` = identity).
fn encode_board_into(
    board: &Board,
    perspective_snake_id: Option<&str>,
    sym: usize,
    grid_out: &mut [f32],
    scalars_out: &mut [f32],
    head_mask_out: &mut [f32],
) -> f32 {
    debug_assert_eq!(grid_out.len(), NUM_CHANNELS * PLANE_SIZE);
    debug_assert_eq!(scalars_out.len(), SCALAR_DIM);
    debug_assert_eq!(head_mask_out.len(), HEAD_MASK_SLOTS * PLANE_SIZE);

    let set_cell = |buf: &mut [f32], ch: usize, gx: usize, gy: usize, val: f32| {
        let (tx, ty) = if sym == 0 {
            (gx, gy)
        } else {
            transform_grid_coord(gx, gy, sym)
        };
        buf[ch * PLANE_SIZE + ty * BOARD_SIZE + tx] = val;
    };

    // Resolve the perspective snake (defaults to snakes[0] if unspecified or not found).
    let my_idx = perspective_snake_id
        .and_then(|id| board.snakes.iter().position(|s| s.id == id))
        .unwrap_or(0);

    let my_raw_len = board
        .snakes
        .get(my_idx)
        .filter(|s| !s.is_eliminated())
        .map(|s| s.body.len())
        .unwrap_or(0);

    let mut my_len = 0.0_f32;
    let mut my_health = 0.0_f32;
    let mut enemy_len = 0.0_f32;
    let mut enemy_health = 0.0_f32;
    let mut max_enemy_raw_len = 0_usize;

    let mut blocked = [false; PLANE_SIZE];
    let mut my_head_grid: Option<(usize, usize)> = None;
    let mut primary_enemy_head: Option<(usize, usize)> = None;
    let mut enemy_heads_grid: Vec<(usize, usize)> = Vec::new();

    for (idx, snake) in board.snakes.iter().enumerate() {
        if snake.is_eliminated() {
            continue;
        }
        let is_me = idx == my_idx;
        let body_ch = if is_me { CH_MY_BODY } else { CH_ENEMY_BODY };
        let head_ch = if is_me { CH_MY_HEAD } else { CH_ENEMY_HEAD };
        let decay_ch = if is_me { CH_MY_DECAY } else { CH_ENEMY_DECAY };
        let body_len = snake.body.len().max(1);
        let tail_is_stacked = body_len >= 2
            && snake.body[body_len - 1].intersect(&snake.body[body_len - 2]);

        // Iterate tail-to-head so if segments overlap (stacked tail), the nearer-to-head
        // decay value wins cleanly.
        for (seg_idx, coord) in snake.body.iter().enumerate().rev() {
            if let Some((gx, gy)) = shift_coord(coord) {
                let decay = (body_len - seg_idx) as f32 / body_len as f32;
                set_cell(grid_out, body_ch, gx, gy, 1.0);
                set_cell(grid_out, decay_ch, gx, gy, decay);
                if seg_idx != body_len - 1 || tail_is_stacked {
                    blocked[gy * BOARD_SIZE + gx] = true;
                }
            }
        }
        if let Some((gx, gy)) = shift_coord(&snake.head) {
            set_cell(grid_out, head_ch, gx, gy, 1.0);
            if is_me {
                my_head_grid = Some((gx, gy));
            } else {
                enemy_heads_grid.push((gx, gy));
                let h2h_val = if my_raw_len > snake.body.len() {
                    1.0
                } else {
                    -1.0
                };
                set_cell(grid_out, CH_H2H, gx, gy, h2h_val);
            }
        }

        let norm_len = snake.body.len() as f32 / (11.0 * 11.0);
        let norm_health = (snake.health as f32) / 100.0;
        if is_me {
            my_len = norm_len;
            my_health = norm_health;
        } else {
            if snake.body.len() > max_enemy_raw_len {
                max_enemy_raw_len = snake.body.len();
            }
            if norm_len > enemy_len
                || (norm_len == enemy_len && norm_health > enemy_health)
            {
                enemy_len = norm_len;
                enemy_health = norm_health;
                if let Some((gx, gy)) = shift_coord(&snake.head) {
                    primary_enemy_head = Some((gx, gy));
                }
            }
        }
    }

    // Channel 6: food.
    for food in &board.food {
        if let Some((gx, gy)) = shift_coord(food) {
            set_cell(grid_out, CH_FOOD, gx, gy, 1.0);
        }
    }

    // Channel 7: walls immediately surrounding the board (for 11x11: x/y == -1 or 11 -> 0 or 12).
    let max_x = ((board.width as usize) + 1).min(BOARD_SIZE - 1);
    let max_y = ((board.height as usize) + 1).min(BOARD_SIZE - 1);
    for x in 0..=max_x {
        set_cell(grid_out, CH_WALL, x, 0, 1.0);
        set_cell(grid_out, CH_WALL, x, max_y, 1.0);
    }
    for y in 0..=max_y {
        set_cell(grid_out, CH_WALL, 0, y, 1.0);
        set_cell(grid_out, CH_WALL, max_x, y, 1.0);
    }

    // Channels 11, 12, 13: BFS reachability & Voronoi territory control.
    let my_starts: Vec<(usize, usize)> = my_head_grid.into_iter().collect();
    let my_dist = bfs_distances(&my_starts, &blocked, max_x, max_y);
    let enemy_dist = bfs_distances(&enemy_heads_grid, &blocked, max_x, max_y);

    let len_diff = ((my_raw_len as f32 - max_enemy_raw_len as f32) / 20.0)
        .clamp(-1.0, 1.0);
    let mut my_reachable = 0_i32;
    let mut enemy_reachable = 0_i32;
    let mut voronoi_diff = 0_i32;

    // Return a bounded, strictly zero-sum positional advantage in [-0.35, +0.35]
    // combining Voronoi territory control, diminishing-returns length advantage,
    // and pocket-pinch safety so mid-game states don't flatten to 0.0.
    let mut my_voronoi = 0_i32;
    let mut enemy_voronoi = 0_i32;

    for gy in 1..max_y {
        for gx in 1..max_x {
            let idx = gy * BOARD_SIZE + gx;
            set_cell(grid_out, CH_MY_HEALTH, gx, gy, my_health);
            set_cell(grid_out, CH_LEN_DIFF, gx, gy, len_diff);

            let md = my_dist[idx];
            let ed = enemy_dist[idx];
            if md < u16::MAX {
                my_reachable += 1;
                set_cell(grid_out, CH_MY_DIST, gx, gy, 1.0 / (1.0 + md as f32));
            }
            if ed < u16::MAX {
                enemy_reachable += 1;
                set_cell(
                    grid_out,
                    CH_ENEMY_DIST,
                    gx,
                    gy,
                    1.0 / (1.0 + ed as f32),
                );
            }
            if md < ed {
                my_voronoi += 1;
                voronoi_diff += 1;
                set_cell(grid_out, CH_VORONOI, gx, gy, 1.0);
            } else if ed < md {
                enemy_voronoi += 1;
                voronoi_diff -= 1;
                set_cell(grid_out, CH_VORONOI, gx, gy, -1.0);
            }
        }
    }

    // Closest reachable food proximity for both snakes.
    let mut my_food_dist = u16::MAX;
    let mut enemy_food_dist = u16::MAX;
    for food in &board.food {
        if let Some((gx, gy)) = shift_coord(food) {
            let idx = gy * BOARD_SIZE + gx;
            if my_dist[idx] < my_food_dist {
                my_food_dist = my_dist[idx];
            }
            if enemy_dist[idx] < enemy_food_dist {
                enemy_food_dist = enemy_dist[idx];
            }
        }
    }
    let my_food_prox = if my_food_dist < u16::MAX {
        1.0 / (1.0 + my_food_dist as f32)
    } else {
        0.0
    };
    let enemy_food_prox = if enemy_food_dist < u16::MAX {
        1.0 / (1.0 + enemy_food_dist as f32)
    } else {
        0.0
    };

    // Build 6 one-hot gather masks in the *transformed* grid coordinate frame:
    // slot 0 = my head, slots 1 + {UP,DOWN,LEFT,RIGHT}_IDX = 4 adjacent cells,
    // slot 5 = primary enemy head.
    if let Some((hx, hy)) = my_head_grid {
        let (thx, thy) = if sym == 0 {
            (hx, hy)
        } else {
            transform_grid_coord(hx, hy, sym)
        };
        head_mask_out[thy * BOARD_SIZE + thx] = 1.0;
        if thy + 1 < BOARD_SIZE {
            head_mask_out
                [(1 + utils::UP_IDX) * PLANE_SIZE + (thy + 1) * BOARD_SIZE + thx] =
                1.0;
        }
        if thy > 0 {
            head_mask_out
                [(1 + utils::DOWN_IDX) * PLANE_SIZE + (thy - 1) * BOARD_SIZE + thx] =
                1.0;
        }
        if thx > 0 {
            head_mask_out
                [(1 + utils::LEFT_IDX) * PLANE_SIZE + thy * BOARD_SIZE + (thx - 1)] =
                1.0;
        }
        if thx + 1 < BOARD_SIZE {
            head_mask_out
                [(1 + utils::RIGHT_IDX) * PLANE_SIZE + thy * BOARD_SIZE + (thx + 1)] =
                1.0;
        }
    }
    if let Some((ex, ey)) = primary_enemy_head {
        let (tex, tey) = if sym == 0 {
            (ex, ey)
        } else {
            transform_grid_coord(ex, ey, sym)
        };
        head_mask_out[5 * PLANE_SIZE + tey * BOARD_SIZE + tex] = 1.0;
    }

    scalars_out[0] = my_len;
    scalars_out[1] = my_health;
    scalars_out[2] = enemy_len;
    scalars_out[3] = enemy_health;
    scalars_out[4] = my_reachable as f32 / (11.0 * 11.0);
    scalars_out[5] = enemy_reachable as f32 / (11.0 * 11.0);
    scalars_out[6] = voronoi_diff as f32 / (11.0 * 11.0);
    scalars_out[7] = my_food_prox;
    scalars_out[8] = enemy_food_prox;

    // Strictly zero-sum (in 2-player) bounded positional advantage in [-0.35, +0.35]:
    //   - Voronoi area control (penalizes wall-hugging/corner-circling, rewards center/cutoffs)
    //   - Diminishing-returns length lead (rewards H2H dominance without suicidal bloating)
    //   - Pocket-safety margin (penalizes entering spaces tighter than 1.5x snake length)
    let voronoi_total = (my_voronoi + enemy_voronoi).max(1) as f32;
    let voronoi_ratio = (my_voronoi - enemy_voronoi) as f32 / voronoi_total;
    let len_adv = ((my_raw_len as f32 - max_enemy_raw_len as f32) / 6.0).tanh();
    let tightness = |reachable: i32, raw_len: usize| -> f32 {
        if raw_len == 0 {
            return 0.0;
        }
        let safe_space = (raw_len as f32) * 1.5;
        if (reachable as f32) < safe_space {
            (1.0 - (reachable as f32) / safe_space).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let my_tight = tightness(my_reachable, my_raw_len);
    let enemy_tight = tightness(enemy_reachable, max_enemy_raw_len);
    (0.20 * voronoi_ratio + 0.15 * len_adv + 0.15 * (enemy_tight - my_tight))
        .clamp(-0.35, 0.35)
}

fn encode_batch_with_syms(
    items: &[(&Board, Option<&str>, usize)],
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor, Vec<f32>), error::Error> {
    let batch = items.len();
    let sample_grid_len = NUM_CHANNELS * PLANE_SIZE;
    let sample_mask_len = HEAD_MASK_SLOTS * PLANE_SIZE;
    let mut grid = vec![0.0_f32; batch * sample_grid_len];
    let mut scalars = vec![0.0_f32; batch * SCALAR_DIM];
    let mut head_masks = vec![0.0_f32; batch * sample_mask_len];
    let mut pos_values = Vec::with_capacity(batch);

    for (i, &(board, perspective, sym)) in items.iter().enumerate() {
        let g_start = i * sample_grid_len;
        let s_start = i * SCALAR_DIM;
        let m_start = i * sample_mask_len;
        let pv = encode_board_into(
            board,
            perspective,
            sym,
            &mut grid[g_start..g_start + sample_grid_len],
            &mut scalars[s_start..s_start + SCALAR_DIM],
            &mut head_masks[m_start..m_start + sample_mask_len],
        );
        pos_values.push(pv);
    }

    let grid_tensor = Tensor::from_vec(
        grid,
        (batch, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE),
        device,
    )?;
    let scalar_tensor = Tensor::from_vec(scalars, (batch, SCALAR_DIM), device)?;
    let mask_tensor = Tensor::from_vec(
        head_masks,
        (batch, HEAD_MASK_SLOTS, PLANE_SIZE),
        device,
    )?;
    Ok((grid_tensor, scalar_tensor, mask_tensor, pos_values))
}

fn encode_batch(
    items: &[(&Board, Option<&str>)],
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor), error::Error> {
    let sym_items: Vec<(&Board, Option<&str>, usize)> =
        items.iter().map(|&(b, p)| (b, p, 0)).collect();
    let (g, s, m, _) = encode_batch_with_syms(&sym_items, device)?;
    Ok((g, s, m))
}

struct ResBlock {
    c1: Conv2d,
    c2: Conv2d,
}

impl ResBlock {
    fn new(channels: usize, vb: VarBuilder) -> Result<Self, candle_core::error::Error> {
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let c1 = conv2d(channels, channels, 3, cfg, vb.pp("c1"))?;
        let c2 = conv2d(channels, channels, 3, cfg, vb.pp("c2"))?;
        Ok(Self { c1, c2 })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor, candle_core::error::Error> {
        let h = self.c1.forward(x)?.relu()?;
        let h = self.c2.forward(&h)?.affine(0.5, 0.0)?;
        (h + x)?.relu()
    }
}

pub struct CommonModel {
    stem: Conv2d,
    blocks: Vec<ResBlock>,

    // Translation- and D4-equivariant per-direction policy scoring head.
    // Scores each of the 4 adjacent destination tiles using shared weights.
    p_norm: candle_nn::LayerNorm,
    p_ln1: Linear,
    pub pn: Linear,

    // Translation- and D4-invariant global + head-focused value head.
    v_norm: candle_nn::LayerNorm,
    v_ln1: Linear,
    pub vn: Linear,

    pub var_map: VarMap,
    pub device: Device,
}

fn select_device() -> Device {
    #[cfg(feature = "cuda")]
    match Device::new_cuda(0) {
        Ok(device) => {
            log::info!("Selected CUDA device 0");
            return device;
        }
        Err(err) => {
            log::warn!("CUDA unavailable, falling back: {}", err);
            eprintln!("WARNING: CUDA unavailable ({}), falling back...", err);
        }
    }

    #[cfg(feature = "metal")]
    match Device::new_metal(0) {
        Ok(device) => {
            log::info!("Selected Metal device 0");
            return device;
        }
        Err(err) => {
            log::warn!("Metal unavailable, falling back: {}", err);
            eprintln!("WARNING: Metal unavailable ({}), falling back...", err);
        }
    }

    log::info!("Selected CPU device");
    Device::Cpu
}

impl CommonModel {
    pub fn new() -> Result<Self, candle_core::error::Error> {
        let var_map = VarMap::new();
        let device = select_device();
        // Input tensor size = [batch, NUM_CHANNELS, 13, 13].
        let vb = VarBuilder::from_varmap(&var_map, DType::F32, &device);

        let pad1 = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let stem = conv2d(NUM_CHANNELS, RES_CHANNELS, 3, pad1, vb.pp("stem"))?;
        let mut blocks = Vec::with_capacity(NUM_RES_BLOCKS);
        for i in 0..NUM_RES_BLOCKS {
            blocks.push(ResBlock::new(RES_CHANNELS, vb.pp(format!("res_{}", i)))?);
        }

        // Per-direction policy input:
        // [dest_feat (C), raw_dest (NUM_CHANNELS), head_feat (C), global_mean (C), scalars (S)].
        let p_in_dim = 3 * RES_CHANNELS + NUM_CHANNELS + SCALAR_DIM;
        let p_norm = candle_nn::layer_norm(p_in_dim, 1e-5, vb.pp("p_norm"))?;
        let p_ln1 = linear(p_in_dim, 64, vb.pp("p_ln1"))?;
        let pn = linear(64, 1, vb.pp("pn"))?;

        // Value input: [global_mean (C), global_max (C), head_feat (C), enemy_head_feat (C), scalars (S)].
        let v_in_dim = 4 * RES_CHANNELS + SCALAR_DIM;
        let v_norm = candle_nn::layer_norm(v_in_dim, 1e-5, vb.pp("v_norm"))?;
        let v_ln1 = linear(v_in_dim, 64, vb.pp("v_ln1"))?;
        let vn = linear(64, 1, vb.pp("vn"))?;

        Ok(Self {
            stem,
            blocks,
            p_norm,
            p_ln1,
            pn,
            v_norm,
            v_ln1,
            vn,
            var_map,
            device,
        })
    }

    pub fn load_weights(
        &mut self,
        path: &str,
    ) -> Result<(), candle_core::error::Error> {
        self.var_map.load(path)
    }

    pub fn save_weights(
        &self,
        path: &str,
    ) -> Result<(), candle_core::error::Error> {
        self.var_map.save(path)
    }

    fn get_optimizer(&self) -> Result<AdamW, candle_core::error::Error> {
        let lr = utils::read_env("TRAIN_LR", 1e-3_f64);
        let weight_decay = utils::read_env("TRAIN_WEIGHT_DECAY", 1e-4_f64);
        AdamW::new(
            self.var_map.all_vars(),
            ParamsAdamW {
                lr,
                weight_decay,
                ..Default::default()
            },
        )
    }

    fn backbone_forward(
        &self,
        x: &Tensor,
    ) -> Result<Tensor, candle_core::error::Error> {
        let mut h = self.stem.forward(x)?.relu()?;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        Ok(h)
    }

    fn extract_local_and_global(
        &self,
        x: &Tensor,
        feat: &Tensor,
        head_masks: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor), candle_core::error::Error>
    {
        let (b, c, _h, _w) = feat.dims4()?;
        // [B, C, 169]
        let feat_flat = feat.reshape((b, c, PLANE_SIZE))?;
        let global_mean = feat_flat.mean(2)?; // [B, C]
        let global_max = feat_flat.max(2)?; // [B, C]
        // [B, 6, 169] x [B, 169, C] -> [B, 6, C]
        let feat_t = feat_flat.transpose(1, 2)?.contiguous()?;
        let local = head_masks.matmul(&feat_t)?;
        let head_feat = local.narrow(1, 0, 1)?.squeeze(1)?.contiguous()?; // [B, C]
        let dest_feats = local.narrow(1, 1, 4)?.contiguous()?; // [B, 4, C]
        let enemy_head_feat = local.narrow(1, 5, 1)?.squeeze(1)?.contiguous()?; // [B, C]

        // Direct skip connection of raw destination-cell channels [B, 4, NUM_CHANNELS].
        let x_t = x
            .reshape((b, NUM_CHANNELS, PLANE_SIZE))?
            .transpose(1, 2)?
            .contiguous()?;
        let raw_local = head_masks.matmul(&x_t)?;
        let raw_dest = raw_local.narrow(1, 1, 4)?.contiguous()?;

        Ok((
            head_feat,
            dest_feats,
            raw_dest,
            enemy_head_feat,
            global_mean,
            global_max,
        ))
    }

    fn policy_head(
        &self,
        head_feat: &Tensor,
        dest_feats: &Tensor,
        raw_dest: &Tensor,
        global_mean: &Tensor,
        scalars: &Tensor,
    ) -> Result<Tensor, candle_core::error::Error> {
        let (b, _dirs, c) = dest_feats.dims3()?;
        let head_rep = head_feat
            .unsqueeze(1)?
            .broadcast_as((b, 4, c))?
            .contiguous()?;
        let mean_rep = global_mean
            .unsqueeze(1)?
            .broadcast_as((b, 4, c))?
            .contiguous()?;
        let scal_rep = scalars
            .unsqueeze(1)?
            .broadcast_as((b, 4, SCALAR_DIM))?
            .contiguous()?;
        let p_in_dim = 3 * c + NUM_CHANNELS + SCALAR_DIM;
        let p_in = Tensor::cat(
            &[
                dest_feats.clone(),
                raw_dest.clone(),
                head_rep,
                mean_rep,
                scal_rep,
            ],
            2,
        )?
        .reshape((b * 4, p_in_dim))?;
        let p = self.p_norm.forward(&p_in)?;
        let p = self.p_ln1.forward(&p)?.relu()?;
        let logits = self.pn.forward(&p)?.reshape((b, 4))?;
        Ok(logits)
    }

    fn value_head(
        &self,
        head_feat: &Tensor,
        enemy_head_feat: &Tensor,
        global_mean: &Tensor,
        global_max: &Tensor,
        scalars: &Tensor,
    ) -> Result<Tensor, candle_core::error::Error> {
        let v_in = Tensor::cat(
            &[
                global_mean.clone(),
                global_max.clone(),
                head_feat.clone(),
                enemy_head_feat.clone(),
                scalars.clone(),
            ],
            1,
        )?;
        let v = self.v_norm.forward(&v_in)?;
        let v = self.v_ln1.forward(&v)?.relu()?;
        self.vn.forward(&v)?.tanh()
    }

    fn forward_both(
        &self,
        x: &Tensor,
        scalars: &Tensor,
        head_masks: &Tensor,
    ) -> Result<(Tensor, Tensor), candle_core::error::Error> {
        let feat = self.backbone_forward(x)?;
        let (
            head_feat,
            dest_feats,
            raw_dest,
            enemy_head_feat,
            global_mean,
            global_max,
        ) = self.extract_local_and_global(x, &feat, head_masks)?;
        let policy_logits = self.policy_head(
            &head_feat,
            &dest_feats,
            &raw_dest,
            &global_mean,
            scalars,
        )?;
        let value = self.value_head(
            &head_feat,
            &enemy_head_feat,
            &global_mean,
            &global_max,
            scalars,
        )?;
        Ok((policy_logits, value))
    }

    fn train(
        &self,
        data: &[MoveLog],
        optimiser: &mut AdamW,
    ) -> Result<(), candle_core::error::Error> {
        if data.is_empty() {
            return Ok(());
        }
        let chunk_size = 256;
        let gamma = utils::read_env("TRAIN_VALUE_GAMMA", 0.96_f32);
        let value_weight = utils::read_env("TRAIN_VALUE_WEIGHT", 2.0_f64);
        let shaping_scale = utils::read_env("TRAIN_POS_SHAPING_SCALE", 1.0_f32);
        let mut rng = thread_rng();

        // Shuffle an index permutation instead of mutating `data` in place so
        // callers' replay buffers preserve FIFO eviction order.
        let mut indices: Vec<usize> = (0..data.len()).collect();
        indices.shuffle(&mut rng);

        let mut total_p_loss = 0.0_f64;
        let mut total_v_loss = 0.0_f64;
        let mut num_chunks = 0_usize;

        for idx_chunk in indices.chunks(chunk_size) {
            // Apply a random D4 dihedral symmetry (0..8) to every training sample
            // for 8x effective data augmentation and rotation/reflection invariance.
            let syms: Vec<usize> =
                (0..idx_chunk.len()).map(|_| rng.gen_range(0..8)).collect();

            let items: Vec<(&Board, Option<&str>, usize)> = idx_chunk
                .iter()
                .zip(syms.iter())
                .map(|(&idx, &sym)| {
                    (&data[idx].board, Some(data[idx].player.as_str()), sym)
                })
                .collect();
            let (batch_tensor, batch_scalar, batch_masks, pos_values) =
                encode_batch_with_syms(&items, &self.device)?;

            // Build policy and value targets directly into contiguous buffers.
            let mut policy_targets = vec![0.0_f32; idx_chunk.len() * 4];
            let mut value_targets = vec![0.0_f32; idx_chunk.len()];
            for (i, (&idx, &sym)) in
                idx_chunk.iter().zip(syms.iter()).enumerate()
            {
                let log = &data[idx];
                let mut raw_policy = [0.0_f32; 4];
                raw_policy[utils::UP_IDX] = log.policy_prior(Dir::UP) as f32;
                raw_policy[utils::DOWN_IDX] =
                    log.policy_prior(Dir::DOWN) as f32;
                raw_policy[utils::LEFT_IDX] =
                    log.policy_prior(Dir::LEFT) as f32;
                raw_policy[utils::RIGHT_IDX] =
                    log.policy_prior(Dir::RIGHT) as f32;
                let sym_policy = transform_policy_probs(raw_policy, sym);

                let p_off = i * 4;
                policy_targets[p_off..p_off + 4].copy_from_slice(&sym_policy);

                // Horizon-blended value target:
                //   outcome * gamma^(T-t) + (1 - gamma^(T-t)) * h(s_t)
                // Terminal outcomes strictly dominate near game end; bounded positional
                // advantage (Voronoi + length + pocket safety) guides open mid-game play.
                let discount = gamma.powi(log.turns_to_end as i32);
                let terminal_outcome = match &log.winner {
                    Some(winner) if *winner == log.player => 1.0_f32,
                    Some(_) => -1.0_f32,
                    None => 0.0_f32,
                };
                let shaped = terminal_outcome * discount
                    + (1.0 - discount) * (shaping_scale * pos_values[i]);
                value_targets[i] = shaped.clamp(-1.0, 1.0);
            }

            let policy_targets = Tensor::from_vec(
                policy_targets,
                (idx_chunk.len(), 4),
                &self.device,
            )?;
            let value_targets = Tensor::from_vec(
                value_targets,
                (idx_chunk.len(), 1),
                &self.device,
            )?;

            // Compute shared backbone ONCE and branch to both policy and value heads.
            let (policy_logits, value_pred) =
                self.forward_both(&batch_tensor, &batch_scalar, &batch_masks)?;
            let policy_loss =
                soft_cross_entropy(&policy_logits, &policy_targets)?;
            let value_loss = candle_nn::loss::mse(&value_pred, &value_targets)?;
            let total_loss =
                policy_loss.add(&value_loss.affine(value_weight, 0.0)?)?;

            optimiser.backward_step(&total_loss)?;
            total_p_loss += policy_loss.to_vec0::<f32>()? as f64;
            total_v_loss += value_loss.to_vec0::<f32>()? as f64;
            num_chunks += 1;
        }
        if num_chunks > 0 {
            let n = num_chunks as f64;
            println!(
                "Trained on {} samples ({} steps) | policy_loss={:.4} value_loss={:.4} total_loss={:.4}",
                data.len(),
                num_chunks,
                total_p_loss / n,
                total_v_loss / n,
                (total_p_loss + total_v_loss) / n,
            );
        }
        Ok(())
    }
}

/// Computes Cross-Entropy loss for soft targets (probability distributions).
///
/// * `logits`: The raw output from the neural network (BEFORE Softmax). Shape: [Batch, Actions]
/// * `targets`: The MCTS probabilities (sum to 1.0). Shape: [Batch, Actions]
pub fn soft_cross_entropy(
    logits: &Tensor,
    targets: &Tensor,
) -> Result<Tensor, candle_core::error::Error> {
    let log_probs = candle_nn::ops::log_softmax(logits, 1)?;
    let weighted_log_probs = targets.mul(&log_probs)?;
    let sum_across_actions = weighted_log_probs.sum(1)?;
    let neg_log_likelihood = sum_across_actions.neg()?;
    let mean_loss = neg_log_likelihood.mean(0)?;
    Ok(mean_loss)
}

pub struct MultiOutputModel {
    common: CommonModel,
}

impl MultiOutputModel {
    pub fn new() -> Result<Self, error::Error> {
        let common = CommonModel::new()?;
        Ok(Self { common })
    }

    pub fn load_weights(
        &mut self,
        path: &str,
    ) -> Result<(), candle_core::error::Error> {
        self.common.load_weights(path)
    }

    pub fn save_weights(
        &self,
        path: &str,
    ) -> Result<(), candle_core::error::Error> {
        self.common.save_weights(path)
    }

    pub fn policy_forward(
        &self,
        x: &Tensor,
        scalars: &Tensor,
        head_masks: &Tensor,
    ) -> Result<Tensor, candle_core::error::Error> {
        let feat = self.common.backbone_forward(x)?;
        let (head_feat, dest_feats, raw_dest, _, global_mean, _) =
            self.common.extract_local_and_global(x, &feat, head_masks)?;
        self.common.policy_head(
            &head_feat,
            &dest_feats,
            &raw_dest,
            &global_mean,
            scalars,
        )
    }

    pub fn value_forward(
        &self,
        x: &Tensor,
        scalars: &Tensor,
        head_masks: &Tensor,
    ) -> Result<Tensor, candle_core::error::Error> {
        let feat = self.common.backbone_forward(x)?;
        let (head_feat, _, _, enemy_head_feat, global_mean, global_max) =
            self.common.extract_local_and_global(x, &feat, head_masks)?;
        self.common.value_head(
            &head_feat,
            &enemy_head_feat,
            &global_mean,
            &global_max,
            scalars,
        )
    }

    pub fn forward_both(
        &self,
        x: &Tensor,
        scalars: &Tensor,
        head_masks: &Tensor,
    ) -> Result<(Tensor, Tensor), candle_core::error::Error> {
        self.common.forward_both(x, scalars, head_masks)
    }

    pub fn device(&self) -> &Device {
        &self.common.device
    }

    pub fn get_optimizer(&self) -> Result<AdamW, error::Error> {
        self.common.get_optimizer()
    }

    pub fn train(
        &self,
        data: &[MoveLog],
        optimiser: &mut AdamW,
    ) -> Result<(), candle_core::error::Error> {
        self.common.train(data, optimiser)
    }
}

fn probs_to_move_policies(probs: &[f32]) -> Vec<MovePolicy> {
    vec![
        MovePolicy {
            dir: utils::RIGHT,
            p: probs[utils::RIGHT_IDX] as f64,
        },
        MovePolicy {
            dir: utils::UP,
            p: probs[utils::UP_IDX] as f64,
        },
        MovePolicy {
            dir: utils::LEFT,
            p: probs[utils::LEFT_IDX] as f64,
        },
        MovePolicy {
            dir: utils::DOWN,
            p: probs[utils::DOWN_IDX] as f64,
        },
    ]
}

// Uses a neural network to evaluate board states.
// Uses RwLock so multiple MCTS threads can run read-only inference concurrently
// while allowing safe weight reloads between training batches.
pub struct NNEvaulator {
    model: RwLock<MultiOutputModel>,
}

impl NNEvaulator {
    pub fn new() -> Result<Self, error::Error> {
        Ok(Self {
            model: RwLock::new(MultiOutputModel::new()?),
        })
    }

    pub fn load_weights(
        &self,
        path: &str,
    ) -> Result<(), candle_core::error::Error> {
        self.model.write().unwrap().load_weights(path)
    }

    // Takes in a single vector of points and encodes them into a 13x13
    // one-hot encoded tensor.
    pub fn one_hot_encode(points: &[Coord]) -> Tensor {
        let mut grid: Vec<f32> = vec![0.0; PLANE_SIZE];

        for coord in points {
            if let Some((gx, gy)) = shift_coord(coord) {
                grid[gy * BOARD_SIZE + gx] = 1.0;
            }
        }
        Tensor::from_vec(grid, (BOARD_SIZE, BOARD_SIZE), &Device::Cpu).unwrap()
    }

    pub fn generate_input_tensor(board: &Board) -> Tensor {
        let mut grid = vec![0.0_f32; NUM_CHANNELS * PLANE_SIZE];
        let mut scalars = [0.0_f32; SCALAR_DIM];
        let mut head_masks = vec![0.0_f32; HEAD_MASK_SLOTS * PLANE_SIZE];
        encode_board_into(board, None, 0, &mut grid, &mut scalars, &mut head_masks);
        Tensor::from_vec(
            grid,
            (NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE),
            &Device::Cpu,
        )
        .unwrap()
    }

    pub fn generate_input_tensor_batch(boards: &[&Board]) -> Tensor {
        let items: Vec<(&Board, Option<&str>)> =
            boards.iter().map(|&b| (b, None)).collect();
        encode_batch(&items, &Device::Cpu).unwrap().0
    }
}

impl Evaluator for NNEvaulator {
    fn predict_winner(&self, board: &Board, current_snake: &str) -> String {
        let val = self.predict_value(board, current_snake, current_snake);
        if val > 0.1 {
            return current_snake.to_string();
        }
        if val < -0.1 {
            board
                .snakes
                .iter()
                .find(|s| s.id != current_snake && !s.is_eliminated())
                .or_else(|| board.snakes.iter().find(|s| s.id != current_snake))
                .map(|s| s.id.clone())
                .unwrap_or_else(|| "tie".to_string())
        } else {
            "tie".to_string()
        }
    }

    fn predict_value(
        &self,
        board: &Board,
        target_snake: &str,
        _current_snake: &str,
    ) -> f32 {
        let model = self.model.read().unwrap();
        let (input, scalars, masks) =
            encode_batch(&[(board, Some(target_snake))], &model.common.device)
                .unwrap();

        let output = model.value_forward(&input, &scalars, &masks).unwrap();
        output.squeeze(0).unwrap().to_vec1::<f32>().unwrap()[0]
    }

    fn predict_best_moves(
        &self,
        board: &Board,
        current_snake: &str,
    ) -> Vec<MovePolicy> {
        let model = self.model.read().unwrap();
        let (input, scalars, masks) =
            encode_batch(&[(board, Some(current_snake))], &model.common.device)
                .unwrap();
        let output = model.policy_forward(&input, &scalars, &masks).unwrap();
        let output = candle_nn::ops::softmax(&output, 1).unwrap();
        let probs = output.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
        probs_to_move_policies(&probs)
    }

    fn evaluate(
        &self,
        board: &Board,
        current_snake: &str,
    ) -> (Vec<MovePolicy>, f32) {
        self.evaluate_batch(&[(board, current_snake)])
            .into_iter()
            .next()
            .unwrap()
    }

    fn evaluate_batch(
        &self,
        items: &[(&Board, &str)],
    ) -> Vec<(Vec<MovePolicy>, f32)> {
        if items.is_empty() {
            return Vec::new();
        }
        let model = self.model.read().unwrap();
        let batch_items: Vec<(&Board, Option<&str>)> =
            items.iter().map(|&(b, s)| (b, Some(s))).collect();
        let (probs, vals) =
            BatchedNNEvaluator::eval_batch(&model, &batch_items)
                .expect("NN evaluate_batch failed");
        probs
            .into_iter()
            .zip(vals.into_iter())
            .map(|(p, v)| (probs_to_move_policies(&p), v))
            .collect()
    }

    fn preferred_leaf_batch_size(&self) -> usize {
        utils::read_env("MCTS_LEAF_BATCH", 16)
    }
}

enum BatchRequest {
    Policy {
        board: Board,
        perspective: String,
        reply: SyncSender<Result<Vec<MovePolicy>, String>>,
    },
    Value {
        board: Board,
        perspective: String,
        reply: SyncSender<Result<f32, String>>,
    },
    Both {
        board: Board,
        perspective: String,
        reply: SyncSender<Result<(Vec<MovePolicy>, f32), String>>,
    },
    BothBatch {
        items: Vec<(Board, String)>,
        reply: SyncSender<Result<Vec<(Vec<MovePolicy>, f32)>, String>>,
    },
    ReloadWeights {
        path: String,
        reply: SyncSender<Result<(), String>>,
    },
    Shutdown,
}

/// Micro-batching inference worker for parallel self-play threads.
/// Coalesces concurrent leaf evaluations into a single batched forward pass.
pub struct BatchedNNEvaluator {
    device: Device,
    tx: Mutex<Sender<BatchRequest>>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl BatchedNNEvaluator {
    pub fn new(
        max_batch_size: usize,
        max_wait: Duration,
    ) -> Result<Self, error::Error> {
        let (tx, rx) = mpsc::channel::<BatchRequest>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<Device, String>>(1);
        let max_batch_size = max_batch_size.max(1);

        let handle = thread::spawn(move || {
            let model = match MultiOutputModel::new() {
                Ok(m) => {
                    let _ = init_tx.send(Ok(m.device().clone()));
                    m
                }
                Err(err) => {
                    let _ = init_tx.send(Err(err.to_string()));
                    return;
                }
            };
            Self::worker_loop(model, rx, max_batch_size, max_wait);
        });

        let device = init_rx
            .recv()
            .map_err(|e| error::Error::Msg(e.to_string()))?
            .map_err(error::Error::Msg)?;

        Ok(Self {
            device,
            tx: Mutex::new(tx),
            handle: Mutex::new(Some(handle)),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn load_weights(&self, path: &str) -> Result<(), String> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.tx
            .lock()
            .unwrap()
            .send(BatchRequest::ReloadWeights {
                path: path.to_string(),
                reply: reply_tx,
            })
            .map_err(|e| e.to_string())?;
        reply_rx.recv().map_err(|e| e.to_string())?
    }

    fn eval_batch(
        model: &MultiOutputModel,
        items: &[(&Board, Option<&str>)],
    ) -> Result<(Vec<[f32; 4]>, Vec<f32>), error::Error> {
        let (input, scalars, masks) =
            encode_batch(items, &model.common.device)?;
        let (policy_logits, values) =
            model.forward_both(&input, &scalars, &masks)?;
        let probs = candle_nn::ops::softmax(&policy_logits, 1)?;
        // Concatenate [probs (4), value (1)] into [B, 5] so we only trigger
        // a SINGLE Metal GPU->CPU sync barrier per batch instead of two.
        let combined = Tensor::cat(&[probs, values], 1)?.to_vec2::<f32>()?;
        let mut out_probs = Vec::with_capacity(combined.len());
        let mut out_vals = Vec::with_capacity(combined.len());
        for row in combined {
            out_probs.push([row[0], row[1], row[2], row[3]]);
            out_vals.push(row[4]);
        }
        Ok((out_probs, out_vals))
    }

    fn worker_loop(
        mut model: MultiOutputModel,
        rx: Receiver<BatchRequest>,
        max_batch_size: usize,
        max_wait: Duration,
    ) {
        let mut pending: Vec<BatchRequest> = Vec::with_capacity(max_batch_size);

        while let Ok(first) = rx.recv() {
            let mut total_items: usize = 0;
            match first {
                BatchRequest::Shutdown => break,
                BatchRequest::ReloadWeights { path, reply } => {
                    let res =
                        model.load_weights(&path).map_err(|e| e.to_string());
                    let _ = reply.send(res);
                    continue;
                }
                req => {
                    total_items += match &req {
                        BatchRequest::BothBatch { items, .. } => items.len(),
                        _ => 1,
                    };
                    pending.push(req);
                }
            }

            let deadline = Instant::now() + max_wait;
            let mut should_shutdown = false;
            let mut deferred_reload: Option<(String, SyncSender<Result<(), String>>)> =
                None;

            while total_items < max_batch_size {
                let remaining = deadline.saturating_duration_since(Instant::now());
                let next = if remaining.is_zero() {
                    rx.try_recv().ok()
                } else {
                    rx.recv_timeout(remaining).ok()
                };
                match next {
                    Some(BatchRequest::Shutdown) => {
                        should_shutdown = true;
                        break;
                    }
                    Some(BatchRequest::ReloadWeights { path, reply }) => {
                        deferred_reload = Some((path, reply));
                        break;
                    }
                    Some(req) => {
                        total_items += match &req {
                            BatchRequest::BothBatch { items, .. } => items.len(),
                            _ => 1,
                        };
                        pending.push(req);
                    }
                    None => break,
                }
            }

            // Flatten all queued requests into ONE GPU forward pass.
            let mut items: Vec<(&Board, Option<&str>)> =
                Vec::with_capacity(total_items);
            for req in &pending {
                match req {
                    BatchRequest::Policy {
                        board, perspective, ..
                    }
                    | BatchRequest::Value {
                        board, perspective, ..
                    }
                    | BatchRequest::Both {
                        board, perspective, ..
                    } => items.push((board, Some(perspective.as_str()))),
                    BatchRequest::BothBatch { items: sub, .. } => {
                        for (board, perspective) in sub {
                            items.push((board, Some(perspective.as_str())));
                        }
                    }
                    _ => unreachable!(),
                }
            }

            match Self::eval_batch(&model, &items) {
                Ok((probs, vals)) => {
                    let mut cursor = 0;
                    for req in pending.drain(..) {
                        match req {
                            BatchRequest::Policy { reply, .. } => {
                                let _ = reply.send(Ok(probs_to_move_policies(
                                    &probs[cursor],
                                )));
                                cursor += 1;
                            }
                            BatchRequest::Value { reply, .. } => {
                                let _ = reply.send(Ok(vals[cursor]));
                                cursor += 1;
                            }
                            BatchRequest::Both { reply, .. } => {
                                let _ = reply.send(Ok((
                                    probs_to_move_policies(&probs[cursor]),
                                    vals[cursor],
                                )));
                                cursor += 1;
                            }
                            BatchRequest::BothBatch { items: sub, reply } => {
                                let n = sub.len();
                                let mut out = Vec::with_capacity(n);
                                for j in 0..n {
                                    out.push((
                                        probs_to_move_policies(&probs[cursor + j]),
                                        vals[cursor + j],
                                    ));
                                }
                                cursor += n;
                                let _ = reply.send(Ok(out));
                            }
                            _ => {}
                        }
                    }
                }
                Err(err) => {
                    let msg = format!(
                        "BatchedNNEvaluator forward pass failed on {:?}: {}",
                        model.device(),
                        err
                    );
                    log::error!("{}", msg);
                    eprintln!("{}", msg);
                    for req in pending.drain(..) {
                        match req {
                            BatchRequest::Policy { reply, .. } => {
                                let _ = reply.send(Err(msg.clone()));
                            }
                            BatchRequest::Value { reply, .. } => {
                                let _ = reply.send(Err(msg.clone()));
                            }
                            BatchRequest::Both { reply, .. } => {
                                let _ = reply.send(Err(msg.clone()));
                            }
                            BatchRequest::BothBatch { reply, .. } => {
                                let _ = reply.send(Err(msg.clone()));
                            }
                            _ => {}
                        }
                    }
                }
            }

            if let Some((path, reply)) = deferred_reload {
                let res = model.load_weights(&path).map_err(|e| e.to_string());
                let _ = reply.send(res);
            }
            if should_shutdown {
                break;
            }
        }
    }
}

impl Drop for BatchedNNEvaluator {
    fn drop(&mut self) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(BatchRequest::Shutdown);
        }
        if let Ok(mut guard) = self.handle.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Evaluator for BatchedNNEvaluator {
    fn predict_winner(&self, board: &Board, current_snake: &str) -> String {
        let val = self.predict_value(board, current_snake, current_snake);
        if val > 0.1 {
            return current_snake.to_string();
        }
        if val < -0.1 {
            board
                .snakes
                .iter()
                .find(|s| s.id != current_snake && !s.is_eliminated())
                .or_else(|| board.snakes.iter().find(|s| s.id != current_snake))
                .map(|s| s.id.clone())
                .unwrap_or_else(|| "tie".to_string())
        } else {
            "tie".to_string()
        }
    }

    fn predict_value(
        &self,
        board: &Board,
        target_snake: &str,
        _current_snake: &str,
    ) -> f32 {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.tx
            .lock()
            .unwrap()
            .send(BatchRequest::Value {
                board: board.clone(),
                perspective: target_snake.to_string(),
                reply: reply_tx,
            })
            .expect("BatchedNNEvaluator worker channel closed");
        reply_rx
            .recv()
            .expect("BatchedNNEvaluator worker terminated unexpectedly")
            .expect("BatchedNNEvaluator value inference failed")
    }

    fn predict_best_moves(
        &self,
        board: &Board,
        current_snake: &str,
    ) -> Vec<MovePolicy> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.tx
            .lock()
            .unwrap()
            .send(BatchRequest::Policy {
                board: board.clone(),
                perspective: current_snake.to_string(),
                reply: reply_tx,
            })
            .expect("BatchedNNEvaluator worker channel closed");
        reply_rx
            .recv()
            .expect("BatchedNNEvaluator worker terminated unexpectedly")
            .expect("BatchedNNEvaluator policy inference failed")
    }

    fn evaluate(
        &self,
        board: &Board,
        current_snake: &str,
    ) -> (Vec<MovePolicy>, f32) {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.tx
            .lock()
            .unwrap()
            .send(BatchRequest::Both {
                board: board.clone(),
                perspective: current_snake.to_string(),
                reply: reply_tx,
            })
            .expect("BatchedNNEvaluator worker channel closed");
        reply_rx
            .recv()
            .expect("BatchedNNEvaluator worker terminated unexpectedly")
            .expect("BatchedNNEvaluator joint inference failed")
    }

    fn evaluate_batch(
        &self,
        items: &[(&Board, &str)],
    ) -> Vec<(Vec<MovePolicy>, f32)> {
        if items.is_empty() {
            return Vec::new();
        }
        let owned: Vec<(Board, String)> = items
            .iter()
            .map(|&(b, s)| (b.clone(), s.to_string()))
            .collect();
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.tx
            .lock()
            .unwrap()
            .send(BatchRequest::BothBatch {
                items: owned,
                reply: reply_tx,
            })
            .expect("BatchedNNEvaluator worker channel closed");
        reply_rx
            .recv()
            .expect("BatchedNNEvaluator worker terminated unexpectedly")
            .expect("BatchedNNEvaluator batch inference failed")
    }

    fn preferred_leaf_batch_size(&self) -> usize {
        utils::read_env("MCTS_LEAF_BATCH", 16)
    }
}

#[cfg(test)]
mod test {
    use crate::config::{self, MonteCarloConfig};
    use crate::montecarlo;
    use crate::test_utils::scenarios::{
        get_board, get_scenario, AVOID_DEATH_ADVANCED, AVOID_DEATH_GET_FOOD,
    };
    use crate::utils::dir_to_string;

    use super::*;

    // Verifies basic behavior about one-hot encoding on a 13x13 grid (-1..=11).
    #[test]
    fn test_one_channel() -> Result<(), Box<dyn std::error::Error>> {
        let vec = vec![
            Coord { x: 10, y: 10 },
            Coord { x: 0, y: 0 },
            Coord { x: 5, y: 5 },
            Coord { x: 3, y: 10 },
            Coord { x: -1, y: 11 },
        ];

        let tensor = NNEvaulator::one_hot_encode(&vec);
        let o_vec = tensor.to_vec2::<f32>()?;

        assert_eq!(o_vec.len(), BOARD_SIZE);
        assert_eq!(o_vec[11][11], 1.0);
        assert_eq!(o_vec[1][1], 1.0);
        assert_eq!(o_vec[6][6], 1.0);
        assert_eq!(o_vec[11][4], 1.0);
        assert_eq!(o_vec[12][0], 1.0);

        Ok(())
    }

    #[test]
    fn generate_input_tensor() -> Result<(), Box<dyn std::error::Error>> {
        let board = get_board();

        let tensor = NNEvaulator::generate_input_tensor(&board.board);

        assert_eq!(tensor.dims(), [NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE]);

        // Verify wall channel sits directly adjacent to 11x11 board edges (0 and 12).
        let channels = tensor.to_vec3::<f32>()?;
        let walls = &channels[CH_WALL];
        for i in 0..BOARD_SIZE {
            assert_eq!(walls[0][i], 1.0);
            assert_eq!(walls[BOARD_SIZE - 1][i], 1.0);
            assert_eq!(walls[i][0], 1.0);
            assert_eq!(walls[i][BOARD_SIZE - 1], 1.0);
        }
        assert_eq!(walls[1][1], 0.0);
        assert_eq!(walls[BOARD_SIZE - 2][BOARD_SIZE - 2], 0.0);

        Ok(())
    }

    #[test]
    fn generate_input_tensor_batch() -> Result<(), Box<dyn std::error::Error>> {
        let board = get_board();
        let boards = vec![&board.board, &board.board];
        let tensor = NNEvaulator::generate_input_tensor_batch(&boards);

        assert_eq!(tensor.dims(), [2, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE]);

        Ok(())
    }

    #[test]
    fn perspective_changes_encoded_channels() -> Result<(), Box<dyn std::error::Error>> {
        let board = get_board().board;
        let id0 = board.snakes[0].id.clone();
        let id1 = board.snakes[1].id.clone();

        let (t0, _, _) = encode_batch(&[(&board, Some(&id0))], &Device::Cpu)?;
        let (t1, _, _) = encode_batch(&[(&board, Some(&id1))], &Device::Cpu)?;

        let c0 = t0.squeeze(0)?.to_vec3::<f32>()?;
        let c1 = t1.squeeze(0)?.to_vec3::<f32>()?;

        // Snake 0's body/head/decay channels in t0 must equal enemy's in t1, and vice versa.
        assert_eq!(c0[CH_MY_BODY], c1[CH_ENEMY_BODY]);
        assert_eq!(c0[CH_MY_HEAD], c1[CH_ENEMY_HEAD]);
        assert_eq!(c0[CH_MY_DECAY], c1[CH_ENEMY_DECAY]);
        assert_eq!(c0[CH_ENEMY_BODY], c1[CH_MY_BODY]);
        assert_eq!(c0[CH_ENEMY_HEAD], c1[CH_MY_HEAD]);
        assert_eq!(c0[CH_ENEMY_DECAY], c1[CH_MY_DECAY]);

        // Positional shaping value must be strictly antisymmetric (zero-sum) for 2 snakes
        // and bounded within [-0.35, +0.35].
        let (_, _, _, pv0) =
            encode_batch_with_syms(&[(&board, Some(&id0), 0)], &Device::Cpu)?;
        let (_, _, _, pv1) =
            encode_batch_with_syms(&[(&board, Some(&id1), 0)], &Device::Cpu)?;
        assert!((-0.35..=0.35).contains(&pv0[0]));
        assert!((-0.35..=0.35).contains(&pv1[0]));
        assert!((pv0[0] + pv1[0]).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn d4_symmetry_preserves_direction_mapping() {
        let head = (6_usize, 6_usize);
        let dir_deltas = [
            (utils::UP_IDX, (0_isize, 1_isize)),
            (utils::DOWN_IDX, (0_isize, -1_isize)),
            (utils::LEFT_IDX, (-1_isize, 0_isize)),
            (utils::RIGHT_IDX, (1_isize, 0_isize)),
        ];
        for sym in 0..8 {
            let (thx, thy) = transform_grid_coord(head.0, head.1, sym);
            for &(dir_idx, (dx, dy)) in &dir_deltas {
                let nx = (head.0 as isize + dx) as usize;
                let ny = (head.1 as isize + dy) as usize;
                let (tnx, tny) = transform_grid_coord(nx, ny, sym);
                let td = (tnx as isize - thx as isize, tny as isize - thy as isize);
                let mut one_hot = [0.0_f32; 4];
                one_hot[dir_idx] = 1.0;
                let t_probs = transform_policy_probs(one_hot, sym);
                let expected_idx = dir_deltas
                    .iter()
                    .find(|&&(_, delta)| delta == td)
                    .unwrap()
                    .0;
                assert_eq!(
                    t_probs[expected_idx], 1.0,
                    "Mismatch for sym={} dir_idx={}",
                    sym, dir_idx
                );
            }
        }
    }

    #[test]
    fn evaulate_board() -> Result<(), Box<dyn std::error::Error>> {
        let board = get_board();
        let nn_eval = NNEvaulator::new()?;

        assert!(!nn_eval.predict_winner(&board.board, &board.you.id).is_empty());

        Ok(())
    }

    #[test]
    fn predict_policy() -> Result<(), Box<dyn std::error::Error>> {
        let board = get_board();
        let nn_eval = NNEvaulator::new()?;

        assert_eq!(
            nn_eval
                .predict_best_moves(&board.board, &board.you.id)
                .len(),
            4
        );

        Ok(())
    }

    #[test]
    fn batched_evaluator_handles_concurrent_requests(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let board = get_board();
        let batched =
            std::sync::Arc::new(BatchedNNEvaluator::new(8, Duration::from_micros(500))?);

        let mut handles = vec![];
        for i in 0..4 {
            let b = board.board.clone();
            let snake_id = board.board.snakes[i % 2].id.clone();
            let eval = batched.clone();
            handles.push(thread::spawn(move || {
                let policy = eval.predict_best_moves(&b, &snake_id);
                let val = eval.predict_value(&b, &snake_id, &snake_id);
                assert_eq!(policy.len(), 4);
                assert!((-1.0..=1.0).contains(&val));
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires trained weights at ../data/models/basic.safetensor"]
    fn verify_policy_layer() -> Result<(), Box<dyn std::error::Error>> {
        let game_state = get_scenario(AVOID_DEATH_GET_FOOD);
        let evaulator = NNEvaulator::new()?;

        let weights = std::path::Path::new("../data/models/basic.safetensor");
        if weights.exists() {
            evaulator.load_weights("../data/models/basic.safetensor")?;
        }
        let moves =
            evaulator.predict_best_moves(&game_state.board, &game_state.you.id);

        let best_move =
            moves.iter().max_by(|m1, m2| m1.p.total_cmp(&m2.p)).unwrap();
        let best_move = dir_to_string(best_move.dir);
        assert_eq!(best_move, "up");

        Ok(())
    }

    #[test]
    #[ignore = "requires trained weights at ../data/models/basic.safetensor"]
    fn verify_value_layer() -> Result<(), Box<dyn std::error::Error>> {
        let game_state = get_scenario(AVOID_DEATH_ADVANCED);
        let evaulator = NNEvaulator::new()?;

        let weights = std::path::Path::new("../data/models/basic.safetensor");
        if weights.exists() {
            evaulator.load_weights("../data/models/basic.safetensor")?;
        }

        let winner =
            evaulator.predict_winner(&game_state.board, &game_state.you.id);

        assert_eq!(winner, "a425095b-604b-4b67-a281-4dac219f4bee");

        Ok(())
    }

    #[test]
    fn back_prop_one_move_log() -> Result<(), Box<dyn std::error::Error>> {
        let game_state = get_scenario(AVOID_DEATH_GET_FOOD);
        let evaulator = NNEvaulator::new()?;

        let mut config = MonteCarloConfig::training(20);
        config.evaulator = config::Evaluator::NEURAL;
        let mut tree = montecarlo::tree::Tree::new(
            config,
            game_state.board.clone(),
            game_state.you.clone(),
        );

        let tree_best_moves = tree.get_best_move_with_policy();

        let move_log = MoveLog {
            player: game_state.you.id.clone(),
            board: game_state.board.clone(),
            winner: Some(game_state.board.snakes[0].id.clone()),
            policy: tree_best_moves.1,
            turns_to_end: 0,
        };

        let model = evaulator.model.read().unwrap();
        model.train(&[move_log], &mut model.get_optimizer()?)?;

        Ok(())
    }
}
