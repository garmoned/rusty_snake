use crate::montecarlo::evaulator::{Evaluator, MovePolicy};
use crate::montecarlo::nn_evaluator::BatchedNNEvaluator;
use crate::utils;
use crate::{
    config::MonteCarloConfig,
    models::{Board, Coord},
    montecarlo::{nn_evaluator::MultiOutputModel, tree::Tree},
};
use candle_nn::AdamW;
use rand::seq::SliceRandom;
use rand::{random, RngExt};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use std::{collections::HashMap, fs};

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct MoveLog {
    // The player who just made the move.
    pub player: String,
    // The board state before the move was made (the state the move was taken on).
    pub board: Board,
    // The player who won from this board state.
    pub winner: Option<String>,
    // Calculated policy prediction for each move.
    pub policy: Vec<MovePolicy>,
    // Number of turns remaining from this move until game end (0 = final turn).
    #[serde(default)]
    pub turns_to_end: u32,
    // Optional explicit terminal value in [-1, 1] (used for 3+/4-player placement rewards).
    #[serde(default)]
    pub outcome_value: Option<f32>,
}
pub enum Dir {
    RIGHT,
    LEFT,
    UP,
    DOWN,
}

impl MoveLog {
    // Returns the index of the winner if found, otherwise None.
    pub fn get_winner_index(&self) -> Option<u32> {
        match &self.winner {
            Some(id) => self
                .board
                .snakes
                .iter()
                .enumerate()
                .find(|(_, bs)| bs.id == *id)
                .map(|(idx, _)| idx as u32),
            None => None,
        }
    }

    fn find_policy(&self, dir: (i32, i32)) -> f64 {
        for pdir in &self.policy {
            if pdir.dir == dir {
                return pdir.p;
            }
        }
        0.0
    }

    pub fn policy_prior(&self, dir: Dir) -> f64 {
        match dir {
            Dir::RIGHT => self.find_policy(utils::RIGHT),
            Dir::LEFT => self.find_policy(utils::LEFT),
            Dir::UP => self.find_policy(utils::UP),
            Dir::DOWN => self.find_policy(utils::DOWN),
        }
    }
}

pub struct DataIterator {
    file_iterator: Box<dyn Iterator<Item = String>>,
    chunk_size: usize,
}

impl DataIterator {}

impl Iterator for DataIterator {
    type Item = Vec<MoveLog>;
    fn next(&mut self) -> Option<Self::Item> {
        let chunk: Vec<MoveLog> = self
            .file_iterator
            .by_ref()
            .take(self.chunk_size)
            .map(|f| {
                println!("file path {}", f);
                serde_json::from_str(&fs::read_to_string(f).unwrap()).unwrap()
            })
            .collect();
        if !chunk.is_empty() {
            Some(chunk)
        } else {
            None
        }
    }
}

const RB_SIZE: usize = 50_000;
const DEFAULT_TRAIN_SAMPLES_PER_BATCH: usize = 4096;
const WEIGHT_PATH: &str = "./data/models/basic.safetensor";
const DEFAULT_TRAIN_MCTS_ITERS: i64 = 150;
const MAX_GAME_TURNS: usize = 500;
const TEMP_ANNEAL_TURNS: usize = 15;

struct MoveLogger {
    current_game: Vec<MoveLog>,
    winners: HashMap<String, f32>,
    games_played: f32,
    buffer: VecDeque<MoveLog>,
}

impl MoveLogger {
    pub fn new() -> MoveLogger {
        Self {
            current_game: vec![],
            winners: HashMap::new(),
            games_played: 0.0,
            buffer: VecDeque::new(),
        }
    }

    /// Samples up to `max_samples` moves uniformly from the replay buffer without
    /// modifying the buffer's chronological FIFO order.
    pub fn sample_training_batch(&self, max_samples: usize) -> Vec<MoveLog> {
        let len = self.buffer.len();
        if len == 0 || max_samples == 0 {
            return Vec::new();
        }
        if len <= max_samples {
            return self.buffer.iter().cloned().collect();
        }
        let mut indices: Vec<usize> = (0..len).collect();
        indices.shuffle(&mut rand::rng());
        indices.truncate(max_samples);
        indices.into_iter().map(|i| self.buffer[i].clone()).collect()
    }

    // Used to merge two move loggers together after.
    // Used to merge batches together after running lots of simulations
    pub fn merge(&mut self, other: MoveLogger) {
        if !self.current_game.is_empty() {
            panic!("Should not be merging with a game in progress");
        }
        self.games_played += other.games_played;
        for (winner, times) in &other.winners {
            let times = times + self.winners.get(winner).unwrap_or(&0.0);
            self.winners.insert(winner.to_owned(), times);
        }
        self.push_to_buffer(other.buffer.into());
    }

    #[allow(dead_code)]
    pub fn log_move(
        &mut self,
        player: &str,
        board: &Board,
        policy: Vec<MovePolicy>,
    ) {
        self.log_move_at_turn(player, board, policy, 0);
    }

    pub fn log_move_at_turn(
        &mut self,
        player: &str,
        board: &Board,
        policy: Vec<MovePolicy>,
        turn: u32,
    ) {
        self.current_game.push(MoveLog {
            player: player.to_string(),
            board: board.clone(),
            winner: None,
            policy,
            // Temporarily store the move's turn; converted to `turns_to_end` on game finish.
            turns_to_end: turn,
            outcome_value: None,
        });
    }

    pub fn log_win(&mut self, winner: &str) {
        let final_turn = self
            .current_game
            .iter()
            .map(|m| m.turns_to_end)
            .max()
            .unwrap_or(0);
        for mv in &mut self.current_game {
            mv.winner = Some(winner.to_string());
            mv.turns_to_end = final_turn.saturating_sub(mv.turns_to_end);
        }
        self.winners.insert(
            winner.to_owned(),
            self.winners.get(winner).unwrap_or(&0.0) + 1.0,
        );
        let game = std::mem::take(&mut self.current_game);
        self.push_to_buffer(game);
        self.games_played += 1.0;
    }

    // Should push to the buffer and push off older moves if the buffer is full.
    fn push_to_buffer(&mut self, vec: Vec<MoveLog>) {
        self.buffer.extend(vec);
        while self.buffer.len() > RB_SIZE {
            self.buffer.pop_front();
        }
    }

    pub fn log_tie(&mut self) {
        let final_turn = self
            .current_game
            .iter()
            .map(|m| m.turns_to_end)
            .max()
            .unwrap_or(0);
        for mv in &mut self.current_game {
            mv.turns_to_end = final_turn.saturating_sub(mv.turns_to_end);
        }
        let game = std::mem::take(&mut self.current_game);
        self.push_to_buffer(game);
        self.games_played += 1.0;
    }

    /// Computes placement-shaped terminal values in `[-1.0, 1.0]` for 3+ player
    /// games (e.g. 4-player Standard: 1st=+1.0, 2nd=+0.10, 3rd=-0.45, 4th=-1.0),
    /// averaging shared rank slots on simultaneous eliminations and setting
    /// per-snake `turns_to_end` relative to each snake's own final turn.
    pub fn log_multiplayer_finish(
        &mut self,
        winner: Option<&str>,
        elim_turns: &HashMap<String, u32>,
        all_snake_ids: &[String],
    ) {
        let n = all_snake_ids.len();
        if n <= 2 {
            match winner {
                Some(w) => self.log_win(w),
                None => self.log_tie(),
            }
            return;
        }

        let final_turn = self
            .current_game
            .iter()
            .map(|m| m.turns_to_end)
            .max()
            .unwrap_or(0);

        // Build rank score table: index 0 = 1st place, index n-1 = last place.
        let mut rank_scores: Vec<f32> = if n == 4 {
            vec![1.0, 0.10, -0.45, -1.0]
        } else if n == 3 {
            vec![1.0, -0.15, -1.0]
        } else {
            (0..n)
                .map(|r| 1.0 - 2.0 * (r as f32) / ((n - 1) as f32))
                .collect()
        };
        if winner.is_none() {
            // Mutual death among top survivors: still reward outliving earlier
            // eliminations, but well below an outright win (+1.0).
            rank_scores[0] = 0.20;
        }

        // Order snakes from best survival to worst: outright winner first, then
        // descending elimination turn (later elimination = better placement).
        let mut ranked: Vec<(&str, u32)> = all_snake_ids
            .iter()
            .map(|id| {
                let key = if winner == Some(id.as_str()) {
                    u32::MAX
                } else {
                    *elim_turns.get(id).unwrap_or(&(final_turn + 1))
                };
                (id.as_str(), key)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1));

        let mut snake_values: HashMap<String, f32> = HashMap::with_capacity(n);
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && ranked[j].1 == ranked[i].1 {
                j += 1;
            }
            let avg_score: f32 =
                rank_scores[i..j].iter().sum::<f32>() / (j - i) as f32;
            for k in i..j {
                snake_values.insert(ranked[k].0.to_string(), avg_score);
            }
            i = j;
        }

        for mv in &mut self.current_game {
            mv.winner = winner.map(|w| w.to_string());
            mv.outcome_value = snake_values.get(&mv.player).copied();
            // Discount relative to THIS snake's own final turn so early eliminations
            // receive full terminal credit on the turn that killed them.
            let snake_end = elim_turns
                .get(&mv.player)
                .copied()
                .unwrap_or(final_turn)
                .min(final_turn);
            mv.turns_to_end = snake_end.saturating_sub(mv.turns_to_end);
        }

        if let Some(w) = winner {
            self.winners.insert(
                w.to_owned(),
                self.winners.get(w).unwrap_or(&0.0) + 1.0,
            );
        }
        let game = std::mem::take(&mut self.current_game);
        self.push_to_buffer(game);
        self.games_played += 1.0;
    }

    #[allow(dead_code)]
    pub fn print_stats(&self) {
        println!("total games played {}", self.games_played);

        for (p, wins) in &self.winners {
            println!(
                "{} won {} % of total games",
                p,
                (wins / self.games_played) * 100.0
            )
        }
    }
}

struct NNAgent {
    starting_snake_id: String,
    config: MonteCarloConfig,
    evaulator: Arc<dyn Evaluator>,
}

impl NNAgent {
    pub fn new(
        snake: String,
        evaulator: Arc<dyn Evaluator>,
        config: MonteCarloConfig,
    ) -> Self {
        Self {
            starting_snake_id: snake,
            config,
            evaulator,
        }
    }
}

impl Agent for NNAgent {
    fn id(&self) -> &str {
        &self.starting_snake_id
    }

    fn get_best_move_with_policy_temp(
        &self,
        board: Board,
        temperature_override: Option<f64>,
    ) -> ((i32, i32), Vec<MovePolicy>) {
        let starting_snake = board.get_snake(&self.starting_snake_id);
        let mut cfg = self.config.clone();
        if let Some(t) = temperature_override {
            cfg.temperature = t;
        }
        let mut tree = Tree::new_with_evaulator(
            cfg,
            board.clone(),
            starting_snake.clone(),
            self.evaulator.clone(),
        );
        tree.get_best_move_with_policy()
    }
}

struct BasicAgent {
    starting_snake_id: String,
    config: MonteCarloConfig,
}

impl BasicAgent {
    #[allow(dead_code)]
    pub fn new(snake: String) -> Self {
        Self::new_with_config(snake, MonteCarloConfig::default())
    }

    pub fn new_with_config(snake: String, config: MonteCarloConfig) -> Self {
        Self {
            starting_snake_id: snake,
            config,
        }
    }
}

impl Agent for BasicAgent {
    fn id(&self) -> &str {
        &self.starting_snake_id
    }

    fn get_best_move_with_policy_temp(
        &self,
        board: Board,
        temperature_override: Option<f64>,
    ) -> ((i32, i32), Vec<MovePolicy>) {
        let starting_snake = board.get_snake(&self.starting_snake_id);
        let mut cfg = self.config.clone();
        if let Some(t) = temperature_override {
            cfg.temperature = t;
        }
        let mut tree = Tree::new(
            cfg,
            board.clone(),
            starting_snake.clone(),
        );
        // Keep the benchmark baseline fixed as pure rollout SM-MCTS.
        tree.set_fpu_reduction(0.0);
        tree.set_root_trap_guard(false);
        tree.get_best_move_with_policy()
    }
}

trait Agent: Sync + Send {
    fn id(&self) -> &str;
    fn get_best_move_with_policy_temp(
        &self,
        board: Board,
        temperature_override: Option<f64>,
    ) -> ((i32, i32), Vec<MovePolicy>);
}

#[derive(Deserialize, Serialize, Debug, Clone, Hash, PartialEq, Eq)]
pub enum RunMode {
    // Runs with training between self plays.
    //
    // Default mode.
    Train,
    // Runs the neural net montecarlo against a pure monte carlo.
    BenchMark,
}

impl std::str::FromStr for RunMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "train" => Ok(RunMode::Train),
            "bench_mark" => Ok(RunMode::BenchMark),
            _ => Err(format!("Invalid RunMode: {}", s)),
        }
    }
}

pub struct TrainerConfig {
    // How many games to play in a batch.
    pub batch_size: u64,
    // How many batches to run.
    pub batches: u64,
    // The mode to run the trainer in.
    //
    // This determines whether we train between batches,
    // only generate move data, or use saved data from a previous run.
    pub run_mode: RunMode,
}

/// Randomizes starting snake positions on the board as 3 distinct contiguous
/// non-overlapping segments so self-play explores diverse games without
/// triggering stacked-body self-collision on turn 0.
fn randomize_starting_board(template: &Board) -> Board {
    let mut board = template.clone();
    let mut rng = rand::rng();
    let width = board.width as i32;
    let height = board.height as i32;

    if width < 5 || height < 5 {
        return board;
    }

    let mut used: Vec<Coord> = Vec::with_capacity(board.snakes.len() * 3);
    let mut heads: Vec<Coord> = Vec::with_capacity(board.snakes.len());
    for snake in &mut board.snakes {
        let mut placed = None;
        for attempt in 0..160 {
            let hx = rng.random_range(2..width - 2);
            let hy = rng.random_range(2..height - 2);
            let dir =
                utils::DIRECTIONS[rng.random_range(0..utils::DIRECTIONS.len())];
            let segs = vec![
                Coord { x: hx, y: hy },
                Coord {
                    x: hx - dir.1,
                    y: hy - dir.0,
                },
                Coord {
                    x: hx - 2 * dir.1,
                    y: hy - 2 * dir.0,
                },
            ];
            let head_ok = attempt >= 100
                || heads.iter().all(|h| {
                    (h.x - hx).abs() + (h.y - hy).abs() >= 3
                });
            if head_ok && segs.iter().all(|c| !used.contains(c)) {
                placed = Some(segs);
                break;
            }
        }
        if let Some(segs) = placed {
            heads.push(segs[0].clone());
            used.extend(segs.iter().cloned());
            snake.head = segs[0].clone();
            snake.body = segs;
            snake.length = 3;
            snake.health = 100;
            snake.eliminated_cause = None;
        }
    }
    board.food.clear();
    board.add_food();
    board
}

// Trains a given model through self play.
pub struct Trainer {
    // The configured agents.
    agents: Vec<Box<dyn Agent + Sync + Send>>,

    // Stores the moves to be trained on between batches.
    move_logger: MoveLogger,

    // Configuration for the trainer.
    config: TrainerConfig,

    // The initial board state template.
    init_board: Board,

    // The network to train.
    model: MultiOutputModel,

    // Optimiser to be used throughout the entire RL training process.
    optimiser: AdamW,

    // Shared batched NN evaluator used by parallel self-play agents.
    evaluator: Arc<BatchedNNEvaluator>,

    // Path for saving/loading safetensors weights.
    weight_path: String,
}

pub struct GameRun {}

fn benchmark_mc_config() -> MonteCarloConfig {
    let default = MonteCarloConfig::default();
    MonteCarloConfig {
        iterations: utils::read_env("BENCH_MCTS_ITERATIONS", default.iterations),
        max_duration: utils::read_env(
            "BENCH_MAX_DURATION_MS",
            default.max_duration,
        ),
        evaulator: crate::config::Evaluator::RANDOM,
        temperature: 0.0,
        exploration_noise: 0.0,
    }
}

impl Trainer {
    pub fn new(
        board: &Board,
        config: TrainerConfig,
    ) -> Result<Self, candle_core::error::Error> {
        let mut agents: Vec<Box<dyn Agent + Sync + Send>> = vec![];

        let sequential_bench = config.run_mode == RunMode::BenchMark
            && utils::read_env("BENCH_SEQUENTIAL", 0_usize) != 0;
        let (max_batch, max_wait) = if sequential_bench {
            (utils::read_env("MCTS_LEAF_BATCH", 16_usize), Duration::ZERO)
        } else {
            (
                ((config.batch_size as usize) * 16).clamp(16, 128),
                Duration::from_micros(300),
            )
        };
        let evaluator = Arc::new(BatchedNNEvaluator::new(max_batch, max_wait)?);
        let eval_trait: Arc<dyn Evaluator> = evaluator.clone();

        let train_iters =
            utils::read_env("TRAIN_MCTS_ITERATIONS", DEFAULT_TRAIN_MCTS_ITERS);
        let weight_path = std::env::var("MODEL_PATH")
            .unwrap_or_else(|_| WEIGHT_PATH.to_string());

        if config.run_mode == RunMode::BenchMark {
            let bench_cfg = benchmark_mc_config();
            for (i, snake) in board.snakes.iter().enumerate() {
                if i == 0 {
                    agents.push(Box::from(NNAgent::new(
                        snake.id.clone(),
                        eval_trait.clone(),
                        bench_cfg.clone(),
                    )));
                } else {
                    agents.push(Box::from(BasicAgent::new_with_config(
                        snake.id.clone(),
                        bench_cfg.clone(),
                    )));
                }
            }
        } else {
            let train_mc_config = MonteCarloConfig::training(train_iters);
            for snake in &board.snakes {
                agents.push(Box::from(NNAgent::new(
                    snake.id.clone(),
                    eval_trait.clone(),
                    train_mc_config.clone(),
                )));
            }
        }

        let mut training_model = MultiOutputModel::new()?;
        if Path::new(&weight_path).exists() {
            // Load existing weights into BOTH the training model and the self-play evaluator
            // so resuming training never overwrites prior progress with random weights.
            training_model.load_weights(&weight_path)?;
            evaluator.load_weights(&weight_path).map_err(|e| {
                candle_core::Error::Msg(format!(
                    "Failed to load evaluator weights: {}",
                    e
                ))
            })?;
            println!("Loaded existing weights from {}", weight_path);
        } else if let Ok(init_path) = std::env::var("INIT_MODEL_PATH") {
            if !init_path.is_empty() && Path::new(&init_path).exists() {
                // Warm-start a new checkpoint (e.g. standard.safetensor) from an
                // existing checkpoint (e.g. basic.safetensor) without modifying it.
                training_model.load_weights(&init_path)?;
                evaluator.load_weights(&init_path).map_err(|e| {
                    candle_core::Error::Msg(format!(
                        "Failed to load init evaluator weights: {}",
                        e
                    ))
                })?;
                println!(
                    "Warm-started from {} (will save new checkpoints to {})",
                    init_path, weight_path
                );
            }
        }
        let optimiser = training_model.get_optimizer()?;

        println!(
            "Trainer initialized (train device: {:?}, eval device: {:?}, weights: {})",
            training_model.device(),
            evaluator.device(),
            weight_path
        );

        Ok(Self {
            agents,
            move_logger: MoveLogger::new(),
            config,
            init_board: board.clone(),
            model: training_model,
            optimiser,
            evaluator,
            weight_path,
        })
    }

    fn train(&mut self) -> Result<(), candle_core::error::Error> {
        let max_samples = utils::read_env(
            "TRAIN_SAMPLES_PER_BATCH",
            DEFAULT_TRAIN_SAMPLES_PER_BATCH,
        );
        let epochs: usize = utils::read_env("TRAIN_EPOCHS", 1);
        for _ in 0..epochs.max(1) {
            let samples = self.move_logger.sample_training_batch(max_samples);
            if samples.is_empty() {
                println!("Skipping training step: replay buffer is empty");
                return Ok(());
            }
            self.model.train(&samples, &mut self.optimiser)?;
        }

        if let Some(parent) = Path::new(&self.weight_path).parent() {
            fs::create_dir_all(parent).map_err(|e| {
                candle_core::Error::Msg(format!(
                    "Failed to create model directory {:?}: {}",
                    parent, e
                ))
            })?;
        }
        self.model.save_weights(&self.weight_path)?;

        // Reload the batched self-play evaluator with the newly saved weights.
        self.evaluator.load_weights(&self.weight_path).map_err(|e| {
            candle_core::Error::Msg(format!(
                "Failed to reload evaluator weights: {}",
                e
            ))
        })
    }

    fn play_game_with_agents(
        &self,
        agents: &[Box<dyn Agent + Sync + Send>],
        anneal_temp: bool,
        move_logger: &mut MoveLogger,
    ) -> crate::board::EndState {
        let mut board = randomize_starting_board(&self.init_board);
        let mut state = board.get_endstate();
        let mut turns = 0;
        let all_snake_ids: Vec<String> =
            board.snakes.iter().map(|s| s.id.clone()).collect();
        let mut elim_turns: HashMap<String, u32> = HashMap::new();
        while !state.is_terminal() && turns < MAX_GAME_TURNS {
            // Snapshot the start-of-turn board so every snake chooses simultaneously
            // from a clean turn boundary without seeing earlier snakes' moves.
            let turn_board = board.clone();
            let temp_override = if anneal_temp {
                Some(if turns < TEMP_ANNEAL_TURNS { 1.0 } else { 0.0 })
            } else {
                None
            };
            let mut chosen_moves: Vec<(String, (i32, i32))> =
                Vec::with_capacity(agents.len());

            for agent in agents {
                if turn_board.get_snake(agent.id()).is_eliminated() {
                    continue;
                }
                let (dir, policy) = agent
                    .get_best_move_with_policy_temp(turn_board.clone(), temp_override);
                move_logger.log_move_at_turn(
                    agent.id(),
                    &turn_board,
                    policy,
                    turns as u32,
                );
                chosen_moves.push((agent.id().to_string(), dir));
            }

            let move_refs: Vec<(&str, (i32, i32))> = chosen_moves
                .iter()
                .map(|(id, dir)| (id.as_str(), *dir))
                .collect();
            state = board.execute_turn(&move_refs);

            for s in &board.snakes {
                if s.is_eliminated() && !elim_turns.contains_key(&s.id) {
                    elim_turns.insert(s.id.clone(), turns as u32);
                }
            }

            // Official Battlesnake standard/duels food rules: minimumFood=1, foodSpawnChance=15%.
            if !state.is_terminal()
                && (board.food.is_empty() || random::<u32>() % 100 < 15)
            {
                board.add_food();
            }
            turns += 1;
        }
        if all_snake_ids.len() >= 3 {
            let winner_opt = match &state {
                crate::board::EndState::Winner(w) => Some(w.as_str()),
                _ => None,
            };
            move_logger.log_multiplayer_finish(
                winner_opt,
                &elim_turns,
                &all_snake_ids,
            );
        } else {
            match &state {
                crate::board::EndState::Winner(winner) => {
                    move_logger.log_win(winner);
                }
                crate::board::EndState::Playing | crate::board::EndState::Tie => {
                    move_logger.log_tie();
                }
            }
        }
        state
    }

    fn play_game(&self, move_logger: &mut MoveLogger) {
        let anneal = self.config.run_mode == RunMode::Train;
        self.play_game_with_agents(&self.agents, anneal, move_logger);
    }

    pub fn play_batch(&mut self) {
        let vs_baseline_pct: u64 = utils::read_env("TRAIN_VS_BASELINE_PCT", 0);
        let train_iters =
            utils::read_env("TRAIN_MCTS_ITERATIONS", DEFAULT_TRAIN_MCTS_ITERS);
        let eval_trait: Arc<dyn Evaluator> = self.evaluator.clone();
        let train_mc_config = MonteCarloConfig::training(train_iters);
        let baseline_train_cfg = MonteCarloConfig {
            iterations: utils::read_env("TRAIN_BASELINE_ITERS", 150),
            max_duration: utils::read_env("TRAIN_BASELINE_MAX_MS", 60),
            evaulator: crate::config::Evaluator::RANDOM,
            temperature: 0.0,
            exploration_noise: 0.0,
        };

        // Run the batch on scoped OS threads rather than the global Rayon pool
        // so threads blocking on BatchedNNEvaluator never deadlock candle-core's
        // CPU Rayon pool.
        let total_games = self.config.batch_size as usize;
        let default_workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let num_workers = utils::read_env("TRAIN_WORKERS", default_workers)
            .max(1)
            .min(total_games.max(1));
        let next_idx = AtomicUsize::new(0);

        let worker_loggers: Vec<MoveLogger> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_workers);
            for _ in 0..num_workers {
                let eval_trait = eval_trait.clone();
                let train_mc_config = train_mc_config.clone();
                let baseline_train_cfg = baseline_train_cfg.clone();
                let next_idx = &next_idx;
                let trainer = &*self;
                handles.push(s.spawn(move || {
                    let mut local_logger = MoveLogger::new();
                    loop {
                        let game_idx =
                            next_idx.fetch_add(1, Ordering::Relaxed) as u64;
                        if game_idx >= trainer.config.batch_size {
                            break;
                        }
                        let use_baseline =
                            trainer.config.run_mode == RunMode::Train
                                && vs_baseline_pct > 0
                                && (game_idx * 100)
                                    / trainer.config.batch_size.max(1)
                                    < vs_baseline_pct;
                        if use_baseline
                            && trainer.init_board.snakes.len() >= 2
                        {
                            let nn_seat = (game_idx as usize)
                                % trainer.init_board.snakes.len();
                            let mixed_agents: Vec<
                                Box<dyn Agent + Sync + Send>,
                            > = trainer
                                .init_board
                                .snakes
                                .iter()
                                .enumerate()
                                .map(
                                    |(idx, snake)| -> Box<
                                        dyn Agent + Sync + Send,
                                    > {
                                        if idx == nn_seat {
                                            Box::new(NNAgent::new(
                                                snake.id.clone(),
                                                eval_trait.clone(),
                                                train_mc_config.clone(),
                                            ))
                                        } else {
                                            Box::new(
                                                BasicAgent::new_with_config(
                                                    snake.id.clone(),
                                                    baseline_train_cfg.clone(),
                                                ),
                                            )
                                        }
                                    },
                                )
                                .collect();
                            trainer.play_game_with_agents(
                                &mixed_agents,
                                true,
                                &mut local_logger,
                            );
                        } else {
                            trainer.play_game(&mut local_logger);
                        }
                    }
                    local_logger
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("play_batch worker panicked"))
                .collect()
        });
        for logs in worker_loggers {
            self.move_logger.merge(logs);
        }
        println!(
            "Finished self play: total_games={} buffer_len={}",
            self.move_logger.games_played,
            self.move_logger.buffer.len()
        );
    }

    /// Runs `num_games` fair seat-swapped games on randomized boards between
    /// the NN agent and the pure MCTS baseline using identical search budgets.
    /// Returns `(nn_wins, baseline_wins, ties)`.
    pub fn run_benchmark_games(
        &self,
        num_games: usize,
        sequential: bool,
    ) -> (usize, usize, usize) {
        let bench_cfg = benchmark_mc_config();
        let eval_trait: Arc<dyn Evaluator> = self.evaluator.clone();
        let num_snakes = self.init_board.snakes.len();
        assert!(num_snakes >= 2, "Benchmark requires at least 2 snakes");

        let play_one = |game_idx: usize| -> i8 {
            let nn_seat = game_idx % num_snakes;
            let nn_snake_id = self.init_board.snakes[nn_seat].id.clone();
            let agents: Vec<Box<dyn Agent + Sync + Send>> = self
                .init_board
                .snakes
                .iter()
                .enumerate()
                .map(|(idx, snake)| -> Box<dyn Agent + Sync + Send> {
                    if idx == nn_seat {
                        Box::new(NNAgent::new(
                            snake.id.clone(),
                            eval_trait.clone(),
                            bench_cfg.clone(),
                        ))
                    } else {
                        Box::new(BasicAgent::new_with_config(
                            snake.id.clone(),
                            bench_cfg.clone(),
                        ))
                    }
                })
                .collect();
            let mut logger = MoveLogger::new();
            match self.play_game_with_agents(&agents, false, &mut logger) {
                crate::board::EndState::Winner(w) if w == nn_snake_id => 1,
                crate::board::EndState::Winner(_) => -1,
                _ => 0,
            }
        };

        let results: Vec<i8> = if sequential {
            (0..num_games).map(play_one).collect()
        } else {
            let default_workers = thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8);
            let num_workers = utils::read_env("BENCH_WORKERS", default_workers)
                .max(1)
                .min(num_games.max(1));
            let next_idx = AtomicUsize::new(0);
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(num_workers);
                for _ in 0..num_workers {
                    let next_idx = &next_idx;
                    let play_one = &play_one;
                    handles.push(s.spawn(move || {
                        let mut out = Vec::new();
                        loop {
                            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= num_games {
                                break;
                            }
                            out.push(play_one(idx));
                        }
                        out
                    }));
                }
                handles
                    .into_iter()
                    .flat_map(|h| {
                        h.join().expect("benchmark worker panicked")
                    })
                    .collect()
            })
        };

        let nn_wins = results.iter().filter(|&&r| r == 1).count();
        let baseline_wins = results.iter().filter(|&&r| r == -1).count();
        let ties = results.iter().filter(|&&r| r == 0).count();
        (nn_wins, baseline_wins, ties)
    }

    fn print_benchmark_summary(
        label: &str,
        nn_wins: usize,
        baseline_wins: usize,
        ties: usize,
    ) {
        let total = (nn_wins + baseline_wins + ties).max(1);
        let decisive = nn_wins + baseline_wins;
        let win_pct_all = (nn_wins as f64 / total as f64) * 100.0;
        let win_pct_decisive = if decisive > 0 {
            (nn_wins as f64 / decisive as f64) * 100.0
        } else {
            0.0
        };
        println!(
            "[{}] NN wins: {} | Baseline MCTS wins: {} | Ties: {} | Win rate: {:.1}% overall ({:.1}% decisive)",
            label, nn_wins, baseline_wins, ties, win_pct_all, win_pct_decisive
        );
    }

    pub fn online_train(&mut self) {
        let bench_every: u64 = utils::read_env("BENCH_EVERY", 0);
        let bench_games: usize = utils::read_env("BENCH_GAMES", 16);
        let mut best_win_rate: f64 = -1.0;

        for batch_idx in 0..self.config.batches {
            println!("=== Batch {}/{} ===", batch_idx + 1, self.config.batches);
            let t0 = Instant::now();
            self.play_batch();
            let sp_secs = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            // Train on the move data collected during the batch and surface any error.
            if let Err(err) = self.train() {
                eprintln!(
                    "Training failed after batch {}: {}",
                    batch_idx + 1,
                    err
                );
                break;
            }
            let tr_secs = t1.elapsed().as_secs_f64();
            println!(
                "Batch {} timing: self_play={:.2}s train={:.2}s",
                batch_idx + 1,
                sp_secs,
                tr_secs
            );

            if bench_every > 0 && (batch_idx + 1) % bench_every == 0 {
                let (nn_w, base_w, ties) =
                    self.run_benchmark_games(bench_games, false);
                Self::print_benchmark_summary(
                    &format!("Bench after batch {}", batch_idx + 1),
                    nn_w,
                    base_w,
                    ties,
                );
                let decisive = nn_w + base_w;
                let rate = if decisive > 0 {
                    nn_w as f64 / decisive as f64
                } else {
                    0.0
                };
                if rate >= best_win_rate {
                    best_win_rate = rate;
                    let best_path = format!("{}.best", self.weight_path);
                    if let Err(e) = self.model.save_weights(&best_path) {
                        eprintln!("Failed to save best checkpoint: {}", e);
                    } else {
                        println!(
                            "Saved new best checkpoint ({:.1}% decisive) to {}",
                            rate * 100.0,
                            best_path
                        );
                    }
                }
            }
        }
    }

    pub fn bench_mark(&mut self) {
        let total_games = (self.config.batch_size * self.config.batches) as usize;
        let sequential = utils::read_env("BENCH_SEQUENTIAL", 0_usize) != 0;
        let bench_cfg = benchmark_mc_config();
        println!(
            "Running {} fair seat-swapped benchmark games (sequential={}, iters={}, max_duration={}ms)...",
            total_games, sequential, bench_cfg.iterations, bench_cfg.max_duration
        );
        let (nn_w, base_w, ties) =
            self.run_benchmark_games(total_games, sequential);
        Self::print_benchmark_summary("Benchmark", nn_w, base_w, ties);
    }

    pub fn run(&mut self) {
        match self.config.run_mode {
            RunMode::Train => self.online_train(),
            RunMode::BenchMark => self.bench_mark(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::montecarlo::evaulator::MovePolicy;
    use crate::test_utils::scenarios::get_board;
    use crate::utils;

    #[test]
    fn test_move_log_policy_prior() {
        let move_log = MoveLog {
            player: "test_snake".to_string(),
            board: get_board().board,
            winner: None,
            policy: vec![
                MovePolicy {
                    dir: utils::RIGHT,
                    p: 0.4,
                },
                MovePolicy {
                    dir: utils::LEFT,
                    p: 0.3,
                },
                MovePolicy {
                    dir: utils::UP,
                    p: 0.2,
                },
                MovePolicy {
                    dir: utils::DOWN,
                    p: 0.1,
                },
            ],
            turns_to_end: 0,
            outcome_value: None,
        };

        assert_eq!(move_log.policy_prior(Dir::RIGHT), 0.4);
        assert_eq!(move_log.policy_prior(Dir::LEFT), 0.3);
        assert_eq!(move_log.policy_prior(Dir::UP), 0.2);
        assert_eq!(move_log.policy_prior(Dir::DOWN), 0.1);
    }

    #[test]
    fn test_move_log_get_winner_index() {
        let board = get_board().board;
        let snake_id = board.snakes[0].id.clone();

        let move_log = MoveLog {
            player: snake_id.clone(),
            board: board.clone(),
            winner: Some(snake_id.clone()),
            policy: vec![],
            turns_to_end: 0,
            outcome_value: None,
        };

        let winner_index = move_log.get_winner_index();
        assert!(winner_index.is_some());
        assert_eq!(winner_index.unwrap(), 0);
    }

    #[test]
    fn test_move_log_get_winner_index_none() {
        let board = get_board().board;

        let move_log = MoveLog {
            player: "test".to_string(),
            board: board,
            winner: None,
            policy: vec![],
            turns_to_end: 0,
            outcome_value: None,
        };

        assert!(move_log.get_winner_index().is_none());
    }

    #[test]
    fn test_move_logger_new() {
        let logger = MoveLogger::new();
        assert_eq!(logger.current_game.len(), 0);
        assert_eq!(logger.games_played, 0.0);
        assert_eq!(logger.buffer.len(), 0);
    }

    #[test]
    fn test_move_logger_log_move() {
        let mut logger = MoveLogger::new();
        let board = get_board().board;
        let policy = vec![MovePolicy {
            dir: utils::RIGHT,
            p: 1.0,
        }];

        logger.log_move("test_snake", &board, policy.clone());

        assert_eq!(logger.current_game.len(), 1);
        assert_eq!(logger.current_game[0].player, "test_snake");
        assert_eq!(logger.current_game[0].policy.len(), 1);
        assert_eq!(logger.current_game[0].winner, None);
    }

    #[test]
    fn test_move_logger_log_win() {
        let mut logger = MoveLogger::new();
        let board = get_board().board;
        let policy = vec![MovePolicy {
            dir: utils::RIGHT,
            p: 1.0,
        }];

        logger.log_move("snake1", &board, policy.clone());
        logger.log_move("snake2", &board, policy.clone());
        logger.log_win("snake1");

        // All moves should have winner set
        assert_eq!(logger.current_game.len(), 0); // Should be cleared after log_win
        assert_eq!(logger.games_played, 1.0);
        assert_eq!(logger.buffer.len(), 2);
        assert_eq!(logger.winners.get("snake1"), Some(&1.0));
    }

    #[test]
    fn test_move_logger_log_tie() {
        let mut logger = MoveLogger::new();
        let board = get_board().board;
        let policy = vec![MovePolicy {
            dir: utils::RIGHT,
            p: 1.0,
        }];

        logger.log_move("snake1", &board, policy.clone());
        logger.log_tie();

        // Current game should be cleared and tie moves kept in buffer with winner = None
        assert_eq!(logger.current_game.len(), 0);
        assert_eq!(logger.games_played, 1.0);
        assert_eq!(logger.buffer.len(), 1);
        assert_eq!(logger.buffer[0].winner, None);
    }

    #[test]
    fn test_fifo_eviction_preserved_after_sampling() {
        let mut logger = MoveLogger::new();
        let board = get_board().board;
        let policy = vec![MovePolicy {
            dir: utils::RIGHT,
            p: 1.0,
        }];

        for i in 0..20 {
            logger.log_move(&format!("snake_{}", i), &board, policy.clone());
            logger.log_win("snake_0");
        }

        // Sampling must not reorder the underlying replay buffer.
        let sampled = logger.sample_training_batch(10);
        assert_eq!(sampled.len(), 10);
        for i in 0..20 {
            assert_eq!(logger.buffer[i].player, format!("snake_{}", i));
        }
    }

    #[test]
    fn test_move_logger_merge() {
        let mut logger1 = MoveLogger::new();
        let mut logger2 = MoveLogger::new();
        let board = get_board().board;
        let policy = vec![MovePolicy {
            dir: utils::RIGHT,
            p: 1.0,
        }];

        logger1.log_move("snake1", &board, policy.clone());
        logger1.log_win("snake1");

        logger2.log_move("snake2", &board, policy.clone());
        logger2.log_win("snake2");

        logger1.merge(logger2);

        assert_eq!(logger1.games_played, 2.0);
        assert_eq!(logger1.buffer.len(), 2);
        assert_eq!(logger1.winners.get("snake1"), Some(&1.0));
        assert_eq!(logger1.winners.get("snake2"), Some(&1.0));
    }

    #[test]
    #[should_panic(expected = "Should not be merging with a game in progress")]
    fn test_move_logger_merge_panics_with_game_in_progress() {
        let mut logger1 = MoveLogger::new();
        let mut logger2 = MoveLogger::new();
        let board = get_board().board;
        let policy = vec![MovePolicy {
            dir: utils::RIGHT,
            p: 1.0,
        }];

        logger1.log_move("snake1", &board, policy.clone());
        logger2.log_move("snake2", &board, policy.clone());
        logger2.log_win("snake2");

        // logger1 has a game in progress, should panic
        logger1.merge(logger2);
    }

    #[test]
    fn test_run_mode_from_str() {
        assert_eq!("train".parse::<RunMode>().unwrap(), RunMode::Train);
        assert_eq!(
            "bench_mark".parse::<RunMode>().unwrap(),
            RunMode::BenchMark
        );
        assert!("invalid".parse::<RunMode>().is_err());
    }

    #[test]
    fn test_agent_id() {
        let board = get_board().board;
        let snake_id = board.snakes[0].id.clone();
        let evaluator: Arc<dyn Evaluator> = Arc::new(
            crate::montecarlo::evaulator::RREvaulator::new(Arc::new(
                crate::montecarlo::tree::SnakeTracker::new(&board),
            )),
        );

        let nn_agent = NNAgent::new(
            snake_id.clone(),
            evaluator,
            MonteCarloConfig::default(),
        );
        assert_eq!(nn_agent.id(), snake_id);

        let basic_agent = BasicAgent::new(snake_id.clone());
        assert_eq!(basic_agent.id(), snake_id);
    }

    #[test]
    fn test_randomize_starting_board() {
        let board = get_board().board;
        let mut randomized = randomize_starting_board(&board);
        assert_eq!(randomized.snakes.len(), board.snakes.len());
        assert_ne!(randomized.snakes[0].head, randomized.snakes[1].head);
        assert_eq!(randomized.food.len(), 1);
        for s in &randomized.snakes {
            assert_eq!(s.body.len(), 3);
            assert_eq!(s.length, 3);
            assert_eq!(s.health, 100);
            assert_ne!(s.body[0], s.body[1]);
            assert_ne!(s.body[1], s.body[2]);
        }
        // Moving snake 0 on turn 0 must not prematurely eliminate snake 1.
        let id0 = randomized.snakes[0].id.clone();
        let valid0 = randomized.get_valid_moves(&id0);
        assert!(!valid0.is_empty());
        randomized.execute(&id0, valid0[0], false);
        assert!(!randomized.snakes[1].is_eliminated());
    }

    // Critical test: Verify that board states are logged BEFORE the move is executed
    // This tests the fix where we log prior_board instead of board after execute()
    #[test]
    fn test_board_state_logged_before_move() {
        let mut logger = MoveLogger::new();
        let mut board = get_board().board;

        // Get initial snake position
        let snake_id = board.snakes[0].id.clone();
        let initial_head = board.get_snake(&snake_id).head.clone();

        // Store board state before move
        let prior_board = board.clone();

        // Create a simple policy
        let policy = vec![MovePolicy {
            dir: utils::RIGHT,
            p: 1.0,
        }];

        // Execute a move (this modifies the board)
        let is_last = false;
        board.execute(&snake_id, utils::RIGHT, is_last);

        // Log with the prior board (before the move)
        logger.log_move(&snake_id, &prior_board, policy);

        // Verify the logged board state matches the state BEFORE the move
        let logged_move = &logger.current_game[0];
        let logged_snake = logged_move.board.get_snake(&snake_id);
        assert_eq!(logged_snake.head, initial_head);

        // Verify the current board state is different (after the move)
        let current_snake = board.get_snake(&snake_id);
        assert_ne!(current_snake.head, initial_head);
    }

    // Test that policy values correspond to the board state they were calculated on
    #[test]
    fn test_policy_corresponds_to_logged_board_state() {
        let mut logger = MoveLogger::new();
        let mut board = get_board().board;
        let snake_id = board.snakes[0].id.clone();

        // Store board before move
        let prior_board = board.clone();

        // Get valid moves for the prior board state
        let valid_moves = prior_board.get_valid_moves(&snake_id);
        assert!(!valid_moves.is_empty());

        // Create a policy that matches the valid moves
        let policy: Vec<MovePolicy> = valid_moves
            .iter()
            .map(|dir| MovePolicy {
                dir: *dir,
                p: 1.0 / valid_moves.len() as f64,
            })
            .collect();

        // Execute move
        if !valid_moves.is_empty() {
            board.execute(&snake_id, valid_moves[0], false);
        }

        // Log with prior board and policy
        logger.log_move(&snake_id, &prior_board, policy.clone());

        // Verify the logged board state has the same valid moves as the policy
        let logged_move = &logger.current_game[0];
        let logged_valid_moves = logged_move.board.get_valid_moves(&snake_id);

        // All policy directions should be valid moves for the logged board state
        for policy_move in &policy {
            assert!(
                logged_valid_moves.contains(&policy_move.dir),
                "Policy move {:?} should be valid for logged board state",
                policy_move.dir
            );
        }
    }

    #[test]
    fn test_move_logger_buffer_size_limit() {
        let mut logger = MoveLogger::new();
        let board = get_board().board;
        let policy = vec![MovePolicy {
            dir: utils::RIGHT,
            p: 1.0,
        }];

        // Add more moves than RB_SIZE
        for _ in 0..(RB_SIZE + 100) {
            logger.log_move("snake1", &board, policy.clone());
            logger.log_win("snake1");
        }

        // Buffer should be capped at RB_SIZE
        assert_eq!(logger.buffer.len(), RB_SIZE);
    }

    #[test]
    fn test_multiplayer_placement_outcomes_and_per_snake_turns_to_end() {
        let board = get_board().board;
        let mut logger = MoveLogger::new();
        let ids = vec![
            "s0".to_string(),
            "s1".to_string(),
            "s2".to_string(),
            "s3".to_string(),
        ];

        // s3 dies on turn 10, s1 & s2 die simultaneously on turn 40, s0 wins on turn 40.
        logger.log_move_at_turn("s3", &board, vec![], 9);
        logger.log_move_at_turn("s3", &board, vec![], 10);
        logger.log_move_at_turn("s1", &board, vec![], 35);
        logger.log_move_at_turn("s2", &board, vec![], 40);
        logger.log_move_at_turn("s0", &board, vec![], 40);

        let mut elims = HashMap::new();
        elims.insert("s3".to_string(), 10);
        elims.insert("s1".to_string(), 40);
        elims.insert("s2".to_string(), 40);
        logger.log_multiplayer_finish(Some("s0"), &elims, &ids);

        assert_eq!(logger.buffer.len(), 5);
        // s3 (4th place) gets -1.0 and turns_to_end relative to turn 10 (1 and 0, not 31 and 30).
        assert_eq!(logger.buffer[0].outcome_value, Some(-1.0));
        assert_eq!(logger.buffer[0].turns_to_end, 1);
        assert_eq!(logger.buffer[1].outcome_value, Some(-1.0));
        assert_eq!(logger.buffer[1].turns_to_end, 0);
        // s1 & s2 tied for 2nd/3rd -> average of (+0.10, -0.45) = -0.175.
        let tied_v = logger.buffer[2].outcome_value.unwrap();
        assert!((tied_v - (-0.175)).abs() < 1e-5, "got {}", tied_v);
        assert_eq!(logger.buffer[2].turns_to_end, 5);
        assert!((logger.buffer[3].outcome_value.unwrap() - (-0.175)).abs() < 1e-5);
        assert_eq!(logger.buffer[3].turns_to_end, 0);
        // s0 (1st place) gets +1.0.
        assert_eq!(logger.buffer[4].outcome_value, Some(1.0));
        assert_eq!(logger.buffer[4].turns_to_end, 0);
    }
}
