use rand::Rng;
use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use crate::{
    board::EndState,
    config::MonteCarloConfig,
    models::{Battlesnake, Board},
    montecarlo::{
        evaulator::{Evaluator, MovePolicy, RREvaulator},
        nn_evaluator::NNEvaulator,
    },
    utils::{self},
};

use super::node_state::{BackpropOutcome, NodeState};

pub type Dir = (i32, i32);

pub struct Tree {
    nodes: Vec<NodeState>,
    snake_tracker: Arc<SnakeTracker>,
    evaluator: Arc<dyn Evaluator>,
    iterations: i64,
    max_duration: u64,
    temperature: f64,
    exploration_noise: f64,
}

pub struct SnakeTracker {
    snake_map: HashMap<String, usize>,
    snake_vec: Vec<String>,
}

impl SnakeTracker {
    pub fn new(board: &Board) -> Self {
        let mut snake_vec = vec![];
        let mut snake_map = HashMap::new();
        for (i, snake) in board.snakes.iter().enumerate() {
            let copy_snake = &snake.id;
            snake_vec.push(copy_snake.clone());
            snake_map.insert(copy_snake.clone(), i);
        }
        Self {
            snake_map,
            snake_vec,
        }
    }

    pub fn get_next_snake(&self, current_snake: &str) -> &str {
        let next_index = self.snake_map[current_snake] + 1;
        &self.snake_vec[next_index % self.snake_vec.len()]
    }

    pub fn get_next_alive_snake<'a>(
        &'a self,
        board: &Board,
        current_snake: &str,
    ) -> &'a str {
        let mut next = self.get_next_snake(current_snake);
        for _ in 0..self.snake_vec.len() {
            if !board.get_snake(next).is_eliminated() {
                return next;
            }
            next = self.get_next_snake(next);
        }
        next
    }

    pub fn get_prev_snake(&self, current_snake: &str) -> &str {
        let current_index = self.snake_map[current_snake];
        let prev_index =
            (current_index + self.snake_vec.len() - 1) % self.snake_vec.len();
        &self.snake_vec[prev_index]
    }
}

impl Tree {
    pub fn new_with_evaulator(
        config: MonteCarloConfig,
        mut starting_board: Board,
        starting_snake: Battlesnake,
        evaluator: Arc<dyn Evaluator>,
    ) -> Self {
        let starting_snake_id = starting_snake.id.clone();
        utils::fix_snake_order(&mut starting_board, starting_snake);
        let snake_tracker = Arc::new(SnakeTracker::new(&starting_board));
        let prev_snake =
            snake_tracker.get_prev_snake(&starting_snake_id).to_string();
        let root =
            NodeState::new_root(starting_board, starting_snake_id, prev_snake);
        let capacity = if config.iterations > 0 {
            (config.iterations as usize).min(16_384)
        } else {
            1024
        };
        let mut nodes = Vec::with_capacity(capacity);
        nodes.push(root);
        Self {
            nodes,
            snake_tracker,
            evaluator,
            iterations: config.iterations,
            max_duration: config.max_duration,
            temperature: config.temperature,
            exploration_noise: config.exploration_noise,
        }
    }

    pub fn new(
        config: MonteCarloConfig,
        mut starting_board: Board,
        starting_snake: Battlesnake,
    ) -> Self {
        let starting_snake_id = starting_snake.id.clone();
        utils::fix_snake_order(&mut starting_board, starting_snake);
        let snake_tracker = Arc::new(SnakeTracker::new(&starting_board));
        let evaluator: Arc<dyn Evaluator> = match config.evaulator {
            crate::config::Evaluator::RANDOM => {
                Arc::new(RREvaulator::new(snake_tracker.clone()))
            }
            crate::config::Evaluator::NEURAL => {
                let nn = NNEvaulator::new().unwrap();
                let weight_path = std::env::var("MODEL_PATH")
                    .unwrap_or_else(|_| "./data/models/basic.safetensor".to_string());
                if std::path::Path::new(&weight_path).exists() {
                    nn.load_weights(&weight_path).unwrap();
                }
                Arc::new(nn)
            }
        };
        let prev_snake =
            snake_tracker.get_prev_snake(&starting_snake_id).to_string();
        let root =
            NodeState::new_root(starting_board, starting_snake_id, prev_snake);
        let mut nodes = Vec::with_capacity(1024);
        nodes.push(root);
        Self {
            nodes,
            snake_tracker,
            evaluator,
            iterations: config.iterations,
            max_duration: config.max_duration,
            temperature: config.temperature,
            exploration_noise: config.exploration_noise,
        }
    }

    fn select_node(&self) -> usize {
        let mut idx = 0;
        while !self.nodes[idx].children.is_empty() {
            let parent_sims = self.nodes[idx].sims();
            idx = *self.nodes[idx]
                .children
                .iter()
                .max_by(|&&a, &&b| {
                    self.nodes[a]
                        .utc_val(parent_sims, &self.snake_tracker)
                        .total_cmp(
                            &self.nodes[b]
                                .utc_val(parent_sims, &self.snake_tracker),
                        )
                })
                .unwrap();
        }
        idx
    }

    fn resolve_active_snake(&mut self, node_idx: usize) -> String {
        let mut active_snake = self.nodes[node_idx].current_snake.clone();
        if self.nodes[node_idx]
            .board_state
            .get_snake(&active_snake)
            .is_eliminated()
        {
            active_snake = self
                .snake_tracker
                .get_next_alive_snake(
                    &self.nodes[node_idx].board_state,
                    &active_snake,
                )
                .to_string();
            self.nodes[node_idx].current_snake = active_snake.clone();
        }
        active_snake
    }

    fn expand_with_policy(
        &mut self,
        node_idx: usize,
        active_snake: &str,
        policy_prediction: &[MovePolicy],
        add_root_noise: bool,
    ) {
        let mut valid_moves = self.nodes[node_idx]
            .board_state
            .get_valid_moves(active_snake);
        if valid_moves.is_empty() {
            // A boxed-in alive snake still submits a forced fatal move so turn
            // resolution (including simultaneous ties) completes accurately.
            valid_moves.push(utils::UP);
        }

        let mut priors: Vec<f64> = valid_moves
            .iter()
            .map(|&dir| NodeState::policy_per_move(policy_prediction, dir))
            .collect();

        // Renormalize policy priors over valid moves.
        let prior_sum: f64 = priors.iter().sum();
        if prior_sum > 0.0 {
            for p in &mut priors {
                *p /= prior_sum;
            }
        } else {
            let uniform = 1.0 / priors.len() as f64;
            for p in &mut priors {
                *p = uniform;
            }
        }

        // Mix Dirichlet(1.0) exploration noise at root when configured for self-play.
        if add_root_noise && self.exploration_noise > 0.0 && priors.len() > 1 {
            let mut rng = rand::thread_rng();
            let mut noise: Vec<f64> = (0..priors.len())
                .map(|_| -rng.gen_range(1e-6_f64..1.0_f64).ln())
                .collect();
            let noise_sum: f64 = noise.iter().sum();
            let eps = self.exploration_noise.clamp(0.0, 1.0);
            for (p, n) in priors.iter_mut().zip(noise.iter_mut()) {
                *p = (1.0 - eps) * *p + eps * (*n / noise_sum);
            }
        }

        let mut child_indices = Vec::with_capacity(valid_moves.len());
        let parent_board = self.nodes[node_idx].board_state.clone();
        for (dir, prior) in valid_moves.into_iter().zip(priors.into_iter()) {
            let mut new_board = parent_board.clone();
            new_board.execute_dir(active_snake, dir);
            let next_snake = self
                .snake_tracker
                .get_next_alive_snake(&new_board, active_snake)
                .to_string();
            let child_idx = self.nodes.len();
            self.nodes.push(NodeState::new_child(
                node_idx,
                new_board,
                next_snake,
                active_snake.to_string(),
                dir,
                prior,
            ));
            child_indices.push(child_idx);
        }
        self.nodes[node_idx].children = child_indices;
    }

    fn expand_root(&mut self) {
        let end_state = self.nodes[0].board_state.get_endstate();
        if end_state.is_terminal() {
            self.nodes[0].terminal_state = Some(end_state);
            return;
        }
        let active_snake = self.resolve_active_snake(0);
        let policy_prediction = self
            .evaluator
            .predict_best_moves(&self.nodes[0].board_state, &active_snake);
        self.expand_with_policy(0, &active_snake, &policy_prediction, true);
    }

    fn back_prop(&mut self, mut node_idx: usize, outcome: &BackpropOutcome) {
        loop {
            self.nodes[node_idx].apply_outcome(outcome);
            match self.nodes[node_idx].parent {
                Some(parent_idx) => node_idx = parent_idx,
                None => break,
            }
        }
    }

    fn apply_virtual_loss(&mut self, mut node_idx: usize, delta_sims: i32, delta_v: f64) {
        loop {
            self.nodes[node_idx].sims += delta_sims;
            self.nodes[node_idx].accumulated_v += delta_v;
            match self.nodes[node_idx].parent {
                Some(parent_idx) => node_idx = parent_idx,
                None => break,
            }
        }
    }

    /// Selects up to `batch_k` leaves using virtual loss, evaluates all non-terminal
    /// leaves in a single batched call, expands them, and backpropagates results.
    /// Returns the number of MCTS iterations completed.
    fn expand_tree_batched(&mut self, batch_k: usize) -> i64 {
        if batch_k <= 1 {
            self.expand_tree();
            return 1;
        }

        let mut pending_leaves: Vec<(usize, String)> = Vec::with_capacity(batch_k);
        let mut completed: i64 = 0;

        for _ in 0..batch_k {
            let leaf_idx = self.select_node();
            let end_state = self.nodes[leaf_idx].board_state.get_endstate();
            match end_state {
                EndState::Winner(winner) => {
                    self.nodes[leaf_idx].terminal_state =
                        Some(EndState::Winner(winner.clone()));
                    self.back_prop(leaf_idx, &BackpropOutcome::Winner(winner));
                    completed += 1;
                }
                EndState::Tie => {
                    self.nodes[leaf_idx].terminal_state = Some(EndState::Tie);
                    self.back_prop(leaf_idx, &BackpropOutcome::Tie);
                    completed += 1;
                }
                EndState::Playing => {
                    if pending_leaves.iter().any(|&(idx, _)| idx == leaf_idx) {
                        // Already queued in this batch; flush batch now so we don't
                        // duplicate evaluation of the same unexpanded leaf.
                        break;
                    }
                    let active_snake = self.resolve_active_snake(leaf_idx);
                    self.apply_virtual_loss(leaf_idx, 1, -1.0);
                    pending_leaves.push((leaf_idx, active_snake));
                }
            }
        }

        if !pending_leaves.is_empty() {
            let eval_results = {
                let items: Vec<(&Board, &str)> = pending_leaves
                    .iter()
                    .map(|(idx, snake)| {
                        (&self.nodes[*idx].board_state, snake.as_str())
                    })
                    .collect();
                self.evaluator.evaluate_batch(&items)
            };

            for ((leaf_idx, active_snake), (policy_prediction, value)) in
                pending_leaves.into_iter().zip(eval_results.into_iter())
            {
                self.apply_virtual_loss(leaf_idx, -1, 1.0);
                self.expand_with_policy(
                    leaf_idx,
                    &active_snake,
                    &policy_prediction,
                    false,
                );
                let outcome = BackpropOutcome::Value {
                    snake_id: active_snake,
                    value: value as f64,
                };
                self.back_prop(leaf_idx, &outcome);
                completed += 1;
            }
        }

        completed.max(1)
    }

    fn expand_tree(&mut self) {
        let leaf_idx = self.select_node();
        let end_state = self.nodes[leaf_idx].board_state.get_endstate();
        let outcome = match end_state {
            EndState::Winner(winner) => {
                self.nodes[leaf_idx].terminal_state =
                    Some(EndState::Winner(winner.clone()));
                BackpropOutcome::Winner(winner)
            }
            EndState::Tie => {
                self.nodes[leaf_idx].terminal_state = Some(EndState::Tie);
                BackpropOutcome::Tie
            }
            EndState::Playing => {
                let active_snake = self.resolve_active_snake(leaf_idx);
                let (policy_prediction, value) = self
                    .evaluator
                    .evaluate(&self.nodes[leaf_idx].board_state, &active_snake);
                self.expand_with_policy(
                    leaf_idx,
                    &active_snake,
                    &policy_prediction,
                    false,
                );
                BackpropOutcome::Value {
                    snake_id: active_snake,
                    value: value as f64,
                }
            }
        };
        self.back_prop(leaf_idx, &outcome);
    }

    pub fn get_root_scores(&self) -> Vec<(Dir, i32)> {
        self.nodes[0]
            .children
            .iter()
            .map(|&idx| (self.nodes[idx].taken_dir, self.nodes[idx].sims))
            .collect()
    }

    pub fn get_best_move(&mut self) -> (i32, i32) {
        self.get_best_move_with_start_time(Instant::now())
    }

    pub fn get_best_move_with_policy(
        &mut self,
    ) -> ((i32, i32), Vec<MovePolicy>) {
        self.move_with_policy_at_time(Instant::now())
    }

    pub fn move_policy(&mut self, start: Instant) -> Vec<MovePolicy> {
        let max_duration = if self.max_duration > 0 {
            Some(Duration::from_millis(self.max_duration))
        } else {
            None
        };
        let max_iters = if self.iterations > 0 {
            Some(self.iterations)
        } else {
            None
        };

        self.expand_root();
        if self.nodes[0].children.is_empty() {
            return Vec::new();
        }
        let leaf_batch = self.evaluator.preferred_leaf_batch_size().max(1);
        let mut iters: i64 = 0;
        loop {
            let step_batch = match max_iters {
                Some(limit) => leaf_batch.min((limit - iters).max(1) as usize),
                None => leaf_batch,
            };
            iters += self.expand_tree_batched(step_batch);
            if let Some(limit) = max_iters {
                if iters >= limit {
                    break;
                }
            }
            if let Some(dur) = max_duration {
                if start.elapsed() >= dur {
                    break;
                }
            }
            // Safety fallback if neither bound was set.
            if max_iters.is_none() && max_duration.is_none() {
                break;
            }
        }

        let child_sim_sum: f64 = self.nodes[0]
            .children
            .iter()
            .map(|&idx| self.nodes[idx].sims())
            .sum();
        let denom = if child_sim_sum > 0.0 {
            child_sim_sum
        } else {
            1.0
        };
        self.nodes[0]
            .children
            .iter()
            .map(|&idx| MovePolicy {
                dir: self.nodes[idx].taken_dir,
                p: self.nodes[idx].sims() / denom,
            })
            .collect()
    }

    fn select_move_from_policy(&self, policy: &[MovePolicy]) -> (i32, i32) {
        if policy.is_empty() {
            return (1, 0);
        }
        if self.temperature > 0.0 {
            let weights: Vec<f64> = policy
                .iter()
                .map(|m| m.p.max(0.0).powf(1.0 / self.temperature))
                .collect();
            let total: f64 = weights.iter().sum();
            if total > 0.0 {
                let mut threshold = rand::thread_rng().gen_range(0.0..total);
                for (m, w) in policy.iter().zip(weights.iter()) {
                    threshold -= *w;
                    if threshold <= 0.0 {
                        return m.dir;
                    }
                }
            }
        }
        policy
            .iter()
            .max_by(|x, y| x.p.total_cmp(&y.p))
            .map(|m| m.dir)
            .unwrap_or((1, 0))
    }

    pub fn move_with_policy_at_time(
        &mut self,
        start: Instant,
    ) -> ((i32, i32), Vec<MovePolicy>) {
        let policy = self.move_policy(start);
        let best_dir = self.select_move_from_policy(&policy);
        (best_dir, policy)
    }

    pub fn get_best_move_with_start_time(
        &mut self,
        start: Instant,
    ) -> (i32, i32) {
        let policy = self.move_policy(start);
        self.select_move_from_policy(&policy)
    }
}

#[cfg(test)]
mod test {

    use super::*;
    use crate::{
        test_utils::scenarios::{
            get_board, get_scenario, AVOID_DEATH_ADVANCED,
            AVOID_DEATH_GET_FOOD, MULTI_SNAKE,
        },
        utils::dir_to_string,
    };

    #[test]
    fn test_avoid_wall() {
        let game_state = get_board();
        let mut tree = Tree::new(
            MonteCarloConfig::default(),
            game_state.board,
            game_state.you,
        );
        let best_move = dir_to_string(tree.get_best_move());
        assert_ne!("up", best_move)
    }

    #[test]
    fn test_avoid_death_get_food() {
        let game_state = get_scenario(AVOID_DEATH_GET_FOOD);
        let copy_board = game_state.board.clone();
        let mut tree = Tree::new(
            MonteCarloConfig::default(),
            game_state.board,
            game_state.you,
        );

        println!("{}", copy_board.to_string());

        let best_move = dir_to_string(tree.get_best_move());
        assert_eq!(best_move, "up")
    }

    #[test]
    fn test_avoid_death_advanced() {
        let game_state = get_scenario(AVOID_DEATH_ADVANCED);
        let copy_board = game_state.board.clone();
        let mut tree = Tree::new(
            MonteCarloConfig::default(),
            game_state.board,
            game_state.you,
        );
        let best_move = dir_to_string(tree.get_best_move());

        println!("{}", copy_board.to_string());

        assert_ne!(best_move, "right")
    }
    #[test]
    fn test_can_handle_multiplayer() {
        let game_state = get_scenario(MULTI_SNAKE);
        let mut tree = Tree::new(
            MonteCarloConfig::default(),
            game_state.board,
            game_state.you,
        );
        assert_eq!(dir_to_string(tree.get_best_move()).is_empty(), false);
    }
}
