use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use candle_core::error;
use candle_core::DType;
use candle_core::Device;
use candle_core::Tensor;
use candle_nn::conv2d_no_bias;
use candle_nn::linear;
use candle_nn::AdamW;
use candle_nn::Conv2d;
use candle_nn::Conv2dConfig;
use candle_nn::Linear;
use candle_nn::Module;
use candle_nn::Optimizer;
use candle_nn::VarBuilder;
use candle_nn::VarMap;
use rand::seq::SliceRandom;
use rand::thread_rng;

use crate::learning::simulation::Dir;
use crate::learning::simulation::MoveLog;
use crate::models::Board;
use crate::models::Coord;
use crate::montecarlo::evaulator::Evaluator;
use crate::montecarlo::evaulator::MovePolicy;
use crate::utils;

// 11x11 board (coords 0..=10) plus 1-cell walls on each side (-1 and 11) => 13x13.
pub const BOARD_SIZE: usize = 13;
const NUM_CHANNELS: usize = 6;
const PLANE_SIZE: usize = BOARD_SIZE * BOARD_SIZE;
// After two 3x3 valid convolutions: 13 -> 11 -> 9, with 64 output channels.
const CONV_OUT_DIM: usize = 64 * (BOARD_SIZE - 4) * (BOARD_SIZE - 4);
const SCALAR_DIM: usize = 4;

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

/// Encodes a single board from `perspective_snake_id`'s point of view directly into
/// pre-allocated grid (`[6, 13, 13]`) and scalar (`[4]`) slices.
fn encode_board_into(
    board: &Board,
    perspective_snake_id: Option<&str>,
    grid_out: &mut [f32],
    scalars_out: &mut [f32],
) {
    debug_assert_eq!(grid_out.len(), NUM_CHANNELS * PLANE_SIZE);
    debug_assert_eq!(scalars_out.len(), SCALAR_DIM);

    // Resolve the perspective snake (defaults to snakes[0] if unspecified or not found).
    let my_idx = perspective_snake_id
        .and_then(|id| board.snakes.iter().position(|s| s.id == id))
        .unwrap_or(0);

    let mut my_len = 0.0_f32;
    let mut my_health = 0.0_f32;
    let mut enemy_len = 0.0_f32;
    let mut enemy_health = 0.0_f32;

    for (idx, snake) in board.snakes.iter().enumerate() {
        if snake.is_eliminated() {
            continue;
        }
        let is_me = idx == my_idx;
        let body_ch = if is_me { 0 } else { 2 };
        let head_ch = if is_me { 1 } else { 3 };

        for coord in &snake.body {
            if let Some((gx, gy)) = shift_coord(coord) {
                grid_out[body_ch * PLANE_SIZE + gy * BOARD_SIZE + gx] = 1.0;
            }
        }
        if let Some((gx, gy)) = shift_coord(&snake.head) {
            grid_out[head_ch * PLANE_SIZE + gy * BOARD_SIZE + gx] = 1.0;
        }

        let norm_len = snake.body.len() as f32 / (11.0 * 11.0);
        let norm_health = (snake.health as f32) / 100.0;
        if is_me {
            my_len = norm_len;
            my_health = norm_health;
        } else if norm_len > enemy_len
            || (norm_len == enemy_len && norm_health > enemy_health)
        {
            enemy_len = norm_len;
            enemy_health = norm_health;
        }
    }

    // Channel 4: food.
    for food in &board.food {
        if let Some((gx, gy)) = shift_coord(food) {
            grid_out[4 * PLANE_SIZE + gy * BOARD_SIZE + gx] = 1.0;
        }
    }

    // Channel 5: walls immediately surrounding the board (for 11x11: x/y == -1 or 11 -> 0 or 12).
    let max_x = ((board.width as usize) + 1).min(BOARD_SIZE - 1);
    let max_y = ((board.height as usize) + 1).min(BOARD_SIZE - 1);
    let wall_offset = 5 * PLANE_SIZE;
    for x in 0..=max_x {
        grid_out[wall_offset + x] = 1.0;
        grid_out[wall_offset + max_y * BOARD_SIZE + x] = 1.0;
    }
    for y in 0..=max_y {
        grid_out[wall_offset + y * BOARD_SIZE] = 1.0;
        grid_out[wall_offset + y * BOARD_SIZE + max_x] = 1.0;
    }

    scalars_out[0] = my_len;
    scalars_out[1] = my_health;
    scalars_out[2] = enemy_len;
    scalars_out[3] = enemy_health;
}

fn encode_batch(
    items: &[(&Board, Option<&str>)],
    device: &Device,
) -> Result<(Tensor, Tensor), error::Error> {
    let batch = items.len();
    let sample_grid_len = NUM_CHANNELS * PLANE_SIZE;
    let mut grid = vec![0.0_f32; batch * sample_grid_len];
    let mut scalars = vec![0.0_f32; batch * SCALAR_DIM];

    for (i, &(board, perspective)) in items.iter().enumerate() {
        let g_start = i * sample_grid_len;
        let s_start = i * SCALAR_DIM;
        encode_board_into(
            board,
            perspective,
            &mut grid[g_start..g_start + sample_grid_len],
            &mut scalars[s_start..s_start + SCALAR_DIM],
        );
    }

    let grid_tensor = Tensor::from_vec(
        grid,
        (batch, NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE),
        device,
    )?;
    let scalar_tensor = Tensor::from_vec(scalars, (batch, SCALAR_DIM), device)?;
    Ok((grid_tensor, scalar_tensor))
}

pub struct CommonModel {
    cv1: Conv2d,
    cv2: Conv2d,

    // Normalization layer.
    ln_norm: candle_nn::LayerNorm,

    ln1: Linear,

    pub pn: Linear,
    pub vn: Linear,

    pub var_map: VarMap,
    pub device: Device,
}

fn select_device() -> Device {
    #[cfg(feature = "cuda")]
    match Device::new_cuda(0) {
        Ok(device) => return device,
        Err(err) => log::warn!("CUDA unavailable, falling back: {}", err),
    }

    #[cfg(feature = "metal")]
    match Device::new_metal(0) {
        Ok(device) => return device,
        Err(err) => log::warn!("Metal unavailable, falling back: {}", err),
    }

    Device::Cpu
}

impl CommonModel {
    pub fn new() -> Result<Self, candle_core::error::Error> {
        let var_map = VarMap::new();
        let device = select_device();
        // Input matrix size = |batch| x 6 x 13 x 13.
        let vb = VarBuilder::from_varmap(&var_map, DType::F32, &device);

        let cv1 =
            conv2d_no_bias(NUM_CHANNELS, 256, 3, Conv2dConfig::default(), vb.pp("cv1"))?;
        let cv2 =
            conv2d_no_bias(256, 64, 3, Conv2dConfig::default(), vb.pp("cv2"))?;

        let ln_norm =
            candle_nn::layer_norm(CONV_OUT_DIM, 1e-5, vb.pp("ln_norm"))?;

        // Output matrix size 5184 = |batch|x64x(13-4)x(13-4) + 4 input scalar dimension.
        let ln1 = linear(CONV_OUT_DIM + SCALAR_DIM, 200, vb.pp("ln1"))?;

        // The policy head - the 4 logits of each direction [UP, DOWN, LEFT, RIGHT].
        let pn = linear(200, 4, vb.pp("pn"))?;

        // The value output head - predicts the expected outcome in [-1, 1] for the
        // perspective snake (encoded in channels 0 and 1).
        let vn = linear(200, 1, vb.pp("vn"))?;
        Ok(Self {
            cv1,
            cv2,
            ln_norm,
            ln1,
            pn,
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
        AdamW::new_lr(self.var_map.all_vars(), 0.0001)
    }

    fn common_forward(
        &self,
        x: &Tensor,
        // In the form Batch X Scalars.
        scalars: &Tensor,
    ) -> Result<Tensor, candle_core::error::Error> {
        let x = self.cv1.forward(x)?;
        let x = x.relu()?;
        let x = self.cv2.forward(&x)?;
        // Flatten everything but the batch dimension.
        let x = x.flatten(1, x.dims().len() - 1)?;
        let x = x.relu()?;
        let x = self.ln_norm.forward(&x)?;

        // Concatenate spatial features with scalar inputs.
        let x = candle_core::Tensor::cat(&[x, scalars.clone()], 1)?;
        let x = self.ln1.forward(&x)?.relu()?;
        Ok(x)
    }

    fn forward_both(
        &self,
        x: &Tensor,
        scalars: &Tensor,
    ) -> Result<(Tensor, Tensor), candle_core::error::Error> {
        let trunk = self.common_forward(x, scalars)?;
        let policy_logits = self.pn.forward(&trunk)?;
        let value = self.vn.forward(&trunk)?.tanh()?;
        Ok((policy_logits, value))
    }

    fn train(
        &self,
        data: &mut [MoveLog],
        optimiser: &mut AdamW,
    ) -> Result<(), candle_core::error::Error> {
        if data.is_empty() {
            return Ok(());
        }
        println!("Training on batch size {} ", data.len());
        let chunk_size = 256;
        println!("Training on breaking batch into chunks of {} ", chunk_size);

        data.shuffle(&mut thread_rng());

        for batch in data.chunks(chunk_size) {
            // Canonicalize every sample from `log.player`'s perspective so channel 0/1
            // always correspond to the player whose policy and outcome are being trained.
            let items: Vec<(&Board, Option<&str>)> = batch
                .iter()
                .map(|l| (&l.board, Some(l.player.as_str())))
                .collect();
            let (batch_tensor, batch_scalar) =
                encode_batch(&items, &self.device)?;

            // Build policy and value targets directly into contiguous buffers.
            let mut policy_targets = vec![0.0_f32; batch.len() * 4];
            let mut value_targets = vec![0.0_f32; batch.len()];
            for (i, log) in batch.iter().enumerate() {
                let p_off = i * 4;
                policy_targets[p_off + utils::UP_IDX] =
                    log.policy_prior(Dir::UP) as f32;
                policy_targets[p_off + utils::DOWN_IDX] =
                    log.policy_prior(Dir::DOWN) as f32;
                policy_targets[p_off + utils::LEFT_IDX] =
                    log.policy_prior(Dir::LEFT) as f32;
                policy_targets[p_off + utils::RIGHT_IDX] =
                    log.policy_prior(Dir::RIGHT) as f32;

                value_targets[i] = match &log.winner {
                    Some(winner) if *winner == log.player => 1.0,
                    Some(_) => -1.0,
                    None => 0.0,
                };
            }

            let policy_targets =
                Tensor::from_vec(policy_targets, (batch.len(), 4), &self.device)?;
            let value_targets =
                Tensor::from_vec(value_targets, (batch.len(), 1), &self.device)?;

            // Compute shared trunk ONCE and branch to both policy and value heads.
            let (policy_logits, value_pred) =
                self.forward_both(&batch_tensor, &batch_scalar)?;
            let policy_loss =
                soft_cross_entropy(&policy_logits, &policy_targets)?;
            let value_loss = candle_nn::loss::mse(&value_pred, &value_targets)?;
            let total_loss = policy_loss.add(&value_loss)?;

            optimiser.backward_step(&total_loss)?;
            println!("Calculated loss: {:?}", total_loss.to_vec0::<f32>());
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
    ) -> Result<Tensor, candle_core::error::Error> {
        let trunk = self.common.common_forward(x, scalars)?;
        self.common.pn.forward(&trunk)
    }

    pub fn value_forward(
        &self,
        x: &Tensor,
        scalars: &Tensor,
    ) -> Result<Tensor, candle_core::error::Error> {
        let trunk = self.common.common_forward(x, scalars)?;
        self.common.vn.forward(&trunk)?.tanh()
    }

    pub fn forward_both(
        &self,
        x: &Tensor,
        scalars: &Tensor,
    ) -> Result<(Tensor, Tensor), candle_core::error::Error> {
        self.common.forward_both(x, scalars)
    }

    pub fn get_optimizer(&self) -> Result<AdamW, error::Error> {
        self.common.get_optimizer()
    }

    pub fn train(
        &self,
        data: &mut [MoveLog],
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
        encode_board_into(board, None, &mut grid, &mut scalars);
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
        let (input, scalars) =
            encode_batch(&[(board, Some(target_snake))], &model.common.device)
                .unwrap();

        let output = model.value_forward(&input, &scalars).unwrap();
        output.squeeze(0).unwrap().to_vec1::<f32>().unwrap()[0]
    }

    fn predict_best_moves(
        &self,
        board: &Board,
        current_snake: &str,
    ) -> Vec<MovePolicy> {
        let model = self.model.read().unwrap();
        let (input, scalars) =
            encode_batch(&[(board, Some(current_snake))], &model.common.device)
                .unwrap();
        let output = model.policy_forward(&input, &scalars).unwrap();
        let output = candle_nn::ops::softmax(&output, 1).unwrap();
        let probs = output.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
        probs_to_move_policies(&probs)
    }
}

enum BatchRequest {
    Policy {
        board: Board,
        perspective: String,
        reply: SyncSender<Vec<MovePolicy>>,
    },
    Value {
        board: Board,
        perspective: String,
        reply: SyncSender<f32>,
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
    tx: Mutex<Sender<BatchRequest>>,
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl BatchedNNEvaluator {
    pub fn new(
        max_batch_size: usize,
        max_wait: Duration,
    ) -> Result<Self, error::Error> {
        let model = MultiOutputModel::new()?;
        let (tx, rx) = mpsc::channel::<BatchRequest>();
        let max_batch_size = max_batch_size.max(1);

        let handle = thread::spawn(move || {
            Self::worker_loop(model, rx, max_batch_size, max_wait);
        });

        Ok(Self {
            tx: Mutex::new(tx),
            handle: Mutex::new(Some(handle)),
        })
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

    fn worker_loop(
        mut model: MultiOutputModel,
        rx: Receiver<BatchRequest>,
        max_batch_size: usize,
        max_wait: Duration,
    ) {
        let mut pending: Vec<BatchRequest> = Vec::with_capacity(max_batch_size);

        while let Ok(first) = rx.recv() {
            match first {
                BatchRequest::Shutdown => break,
                BatchRequest::ReloadWeights { path, reply } => {
                    let res =
                        model.load_weights(&path).map_err(|e| e.to_string());
                    let _ = reply.send(res);
                    continue;
                }
                req => pending.push(req),
            }

            let deadline = Instant::now() + max_wait;
            let mut should_shutdown = false;
            let mut deferred_reload: Option<(String, SyncSender<Result<(), String>>)> =
                None;

            while pending.len() < max_batch_size {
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
                    Some(req) => pending.push(req),
                    None => break,
                }
            }

            // Run ONE batched forward pass for all queued policy + value requests.
            let items: Vec<(&Board, Option<&str>)> = pending
                .iter()
                .map(|req| match req {
                    BatchRequest::Policy {
                        board, perspective, ..
                    }
                    | BatchRequest::Value {
                        board, perspective, ..
                    } => (board, Some(perspective.as_str())),
                    _ => unreachable!(),
                })
                .collect();

            if let Ok((input, scalars)) =
                encode_batch(&items, &model.common.device)
            {
                if let Ok((policy_logits, values)) =
                    model.forward_both(&input, &scalars)
                {
                    let probs = candle_nn::ops::softmax(&policy_logits, 1)
                        .unwrap()
                        .to_vec2::<f32>()
                        .unwrap();
                    let vals = values.to_vec2::<f32>().unwrap();

                    for (i, req) in pending.drain(..).enumerate() {
                        match req {
                            BatchRequest::Policy { reply, .. } => {
                                let _ =
                                    reply.send(probs_to_move_policies(&probs[i]));
                            }
                            BatchRequest::Value { reply, .. } => {
                                let _ = reply.send(vals[i][0]);
                            }
                            _ => {}
                        }
                    }
                }
            }
            pending.clear();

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
            .unwrap();
        reply_rx.recv().unwrap()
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
            .unwrap();
        reply_rx.recv().unwrap()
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

        assert_eq!(tensor.dims(), [6, BOARD_SIZE, BOARD_SIZE]);

        // Verify wall channel sits directly adjacent to 11x11 board edges (0 and 12).
        let channels = tensor.to_vec3::<f32>()?;
        let walls = &channels[5];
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

        assert_eq!(tensor.dims(), [2, 6, BOARD_SIZE, BOARD_SIZE]);

        Ok(())
    }

    #[test]
    fn perspective_changes_encoded_channels() -> Result<(), Box<dyn std::error::Error>> {
        let board = get_board().board;
        let id0 = board.snakes[0].id.clone();
        let id1 = board.snakes[1].id.clone();

        let (t0, _) = encode_batch(&[(&board, Some(&id0))], &Device::Cpu)?;
        let (t1, _) = encode_batch(&[(&board, Some(&id1))], &Device::Cpu)?;

        let c0 = t0.squeeze(0)?.to_vec3::<f32>()?;
        let c1 = t1.squeeze(0)?.to_vec3::<f32>()?;

        // Snake 0's body channel in t0 must equal enemy's body channel in t1, and vice versa.
        assert_eq!(c0[0], c1[2]);
        assert_eq!(c0[1], c1[3]);
        assert_eq!(c0[2], c1[0]);
        assert_eq!(c0[3], c1[1]);
        Ok(())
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
        };

        let model = evaulator.model.read().unwrap();
        model.train(&mut vec![move_log], &mut model.get_optimizer()?)?;

        Ok(())
    }
}
