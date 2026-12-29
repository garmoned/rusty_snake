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

use super::node_state::{BackpropOutcome, NodeState, SnakeActionStats};

pub type Dir = (i32, i32);

/// Simultaneous-Move Monte Carlo Tree Search (Decoupled PUCT).
/// Every node represents a synchronized start-of-turn Battlesnake board; all
/// alive snakes select actions simultaneously and transition via `execute_turn`.
pub struct Tree {
    nodes: Vec<NodeState>,
    target_snake_id: String,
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
        let end_state = starting_board.get_endstate();
        let terminal = if end_state.is_terminal() {
            Some(end_state)
        } else {
            None
        };
        let root = NodeState::new(starting_board, terminal);
        let capacity = if config.iterations > 0 {
            (config.iterations as usize).min(16_384)
        } else {
            1024
        };
        let mut nodes = Vec::with_capacity(capacity);
        nodes.push(root);
        Self {
            nodes,
            target_snake_id: starting_snake_id,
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
        utils::fix_snake_order(&mut starting_board, starting_snake.clone());
        let snake_tracker = Arc::new(SnakeTracker::new(&starting_board));
        let evaluator: Arc<dyn Evaluator> = match config.evaulator {
            crate::config::Evaluator::RANDOM => {
                Arc::new(RREvaulator::new(snake_tracker))
            }
            crate::config::Evaluator::NEURAL => {
                let nn = NNEvaulator::new().unwrap();
                let weight_path = std::env::var("MODEL_PATH").unwrap_or_else(
                    |_| "./data/models/basic.safetensor".to_string(),
                );
                if std::path::Path::new(&weight_path).exists() {
                    nn.load_weights(&weight_path).unwrap();
                }
                Arc::new(nn)
            }
        };
        Self::new_with_evaulator(config, starting_board, starting_snake, evaluator)
    }

    fn expand_node_with_policies(
        &mut self,
        node_idx: usize,
        alive_ids: &[String],
        policies: &[Vec<MovePolicy>],
        add_root_noise: bool,
    ) {
        let mut stats = Vec::with_capacity(alive_ids.len());
        for (p_idx, (snake_id, policy_pred)) in
            alive_ids.iter().zip(policies.iter()).enumerate()
        {
            let mut valid_moves =
                self.nodes[node_idx].board_state.get_valid_moves(snake_id);
            if valid_moves.is_empty() {
                valid_moves.push(utils::UP);
            }

            let mut priors: Vec<f64> = valid_moves
                .iter()
                .map(|&dir| NodeState::policy_per_move(policy_pred, dir))
                .collect();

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

            // Mix Dirichlet(1.0) exploration noise at root for the target snake during self-play.
            if add_root_noise
                && p_idx == 0
                && self.exploration_noise > 0.0
                && priors.len() > 1
            {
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

            stats.push(SnakeActionStats::new(
                snake_id.clone(),
                valid_moves,
                priors,
            ));
        }
        self.nodes[node_idx].snake_stats = stats;
        self.nodes[node_idx].expanded = true;
    }

    fn expand_root(&mut self) {
        if self.nodes[0].terminal_state.is_some() {
            return;
        }
        let alive_ids = self.nodes[0].alive_snake_ids();
        if alive_ids.is_empty() {
            return;
        }
        let eval_out = {
            let items = [(&self.nodes[0].board_state, alive_ids.as_slice())];
            self.evaluator.evaluate_simultaneous_batch(&items)
        };
        let policies: Vec<Vec<MovePolicy>> = eval_out
            .into_iter()
            .next()
            .unwrap()
            .into_iter()
            .map(|(p, _)| p)
            .collect();
        self.expand_node_with_policies(0, &alive_ids, &policies, true);
    }

    /// Descends from root using decoupled PUCT for all alive snakes at each node,
    /// lazily creating a child board via `execute_turn` on first visit to a joint action.
    fn select_leaf(&mut self) -> (usize, Vec<(usize, Vec<usize>)>) {
        let mut path: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut curr = 0;

        loop {
            if self.nodes[curr].terminal_state.is_some()
                || !self.nodes[curr].expanded
            {
                return (curr, path);
            }

            let parent_sims = self.nodes[curr].sims as f64;
            let num_snakes = self.nodes[curr].snake_stats.len();
            let mut chosen = Vec::with_capacity(num_snakes);
            let mut key: u64 = 0;
            for p in 0..num_snakes {
                let a =
                    self.nodes[curr].snake_stats[p].select_action(parent_sims);
                key |= (a as u64) << (2 * p);
                chosen.push(a);
            }
            path.push((curr, chosen));

            if let Some(&(_, child_idx)) =
                self.nodes[curr].children.iter().find(|&&(k, _)| k == key)
            {
                curr = child_idx;
                continue;
            }

            // Lazily execute the joint simultaneous turn to create the new child node.
            let mut next_board = self.nodes[curr].board_state.clone();
            let chosen_ref = &path.last().unwrap().1;
            let moves: Vec<(&str, Dir)> = self.nodes[curr]
                .snake_stats
                .iter()
                .enumerate()
                .map(|(p, st)| (st.snake_id.as_str(), st.dirs[chosen_ref[p]]))
                .collect();
            let end_state = next_board.execute_turn(&moves);
            let terminal = if end_state.is_terminal() {
                Some(end_state)
            } else {
                None
            };
            let child_idx = self.nodes.len();
            self.nodes.push(NodeState::new(next_board, terminal));
            self.nodes[curr].children.push((key, child_idx));
            return (child_idx, path);
        }
    }

    fn apply_virtual_loss(
        &mut self,
        path: &[(usize, Vec<usize>)],
        delta_sims: i32,
        delta_v: f64,
    ) {
        for (node_idx, chosen) in path {
            let node = &mut self.nodes[*node_idx];
            node.sims += delta_sims;
            for (p, &a) in chosen.iter().enumerate() {
                node.snake_stats[p].visits[a] += delta_sims;
                node.snake_stats[p].total_value[a] += delta_v;
            }
        }
    }

    fn back_prop(
        &mut self,
        path: &[(usize, Vec<usize>)],
        outcome: &BackpropOutcome,
    ) {
        for (node_idx, chosen) in path {
            let node = &mut self.nodes[*node_idx];
            node.sims += 1;
            for (p, &a) in chosen.iter().enumerate() {
                let v = outcome.value_for(&node.snake_stats[p].snake_id);
                node.snake_stats[p].visits[a] += 1;
                node.snake_stats[p].total_value[a] += v;
            }
        }
    }

    /// Selects up to `batch_k` leaves using virtual loss, evaluates all non-terminal
    /// leaves simultaneously in a single batched call, expands them, and backpropagates.
    fn expand_tree_batched(&mut self, batch_k: usize) -> i64 {
        let mut pending: Vec<(usize, Vec<String>, Vec<(usize, Vec<usize>)>)> =
            Vec::with_capacity(batch_k);
        let mut completed: i64 = 0;

        for _ in 0..batch_k.max(1) {
            let (leaf_idx, path) = self.select_leaf();
            if let Some(ref terminal) = self.nodes[leaf_idx].terminal_state {
                let outcome = match terminal {
                    EndState::Winner(winner) => {
                        BackpropOutcome::Winner(winner.clone())
                    }
                    EndState::Tie => BackpropOutcome::Tie,
                    EndState::Playing => BackpropOutcome::Tie,
                };
                self.back_prop(&path, &outcome);
                completed += 1;
                continue;
            }

            if pending.iter().any(|(idx, _, _)| *idx == leaf_idx) {
                // Already queued in this batch; flush now instead of double-evaluating.
                break;
            }

            let alive_ids = self.nodes[leaf_idx].alive_snake_ids();
            if alive_ids.is_empty() {
                self.nodes[leaf_idx].terminal_state = Some(EndState::Tie);
                self.back_prop(&path, &BackpropOutcome::Tie);
                completed += 1;
                continue;
            }

            if batch_k > 1 {
                self.apply_virtual_loss(&path, 1, -1.0);
            }
            pending.push((leaf_idx, alive_ids, path));
        }

        if !pending.is_empty() {
            let batch_results = {
                let items: Vec<(&Board, &[String])> = pending
                    .iter()
                    .map(|(idx, ids, _)| {
                        (&self.nodes[*idx].board_state, ids.as_slice())
                    })
                    .collect();
                self.evaluator.evaluate_simultaneous_batch(&items)
            };

            for ((leaf_idx, alive_ids, path), per_snake_eval) in
                pending.into_iter().zip(batch_results.into_iter())
            {
                if batch_k > 1 {
                    self.apply_virtual_loss(&path, -1, 1.0);
                }

                let mut policies = Vec::with_capacity(per_snake_eval.len());
                let mut raw_values = Vec::with_capacity(per_snake_eval.len());
                for (pol, val) in per_snake_eval {
                    policies.push(pol);
                    raw_values.push(val as f64);
                }

                self.expand_node_with_policies(
                    leaf_idx,
                    &alive_ids,
                    &policies,
                    false,
                );

                // In 2-player zero-sum games, symmetrize the two perspective values
                // to halve variance and enforce exact zero-sum consistency.
                let outcome = if alive_ids.len() == 2 {
                    let v0 = 0.5 * (raw_values[0] - raw_values[1]);
                    BackpropOutcome::PerSnake(vec![
                        (alive_ids[0].clone(), v0),
                        (alive_ids[1].clone(), -v0),
                    ])
                } else {
                    BackpropOutcome::PerSnake(
                        alive_ids
                            .into_iter()
                            .zip(raw_values.into_iter())
                            .collect(),
                    )
                };
                self.back_prop(&path, &outcome);
                completed += 1;
            }
        }

        completed.max(1)
    }

    fn target_root_stats(&self) -> Option<&SnakeActionStats> {
        self.nodes[0]
            .snake_stats
            .iter()
            .find(|st| st.snake_id == self.target_snake_id)
    }

    pub fn get_root_scores(&self) -> Vec<(Dir, i32)> {
        match self.target_root_stats() {
            Some(st) => st
                .dirs
                .iter()
                .zip(st.visits.iter())
                .map(|(&d, &v)| (d, v))
                .collect(),
            None => Vec::new(),
        }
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
        if !self.nodes[0].expanded || self.target_root_stats().is_none() {
            return Vec::new();
        }

        // Each leaf evaluates all alive snakes simultaneously, so scale leaf_batch
        // so GPU/BLAS forward passes stay near the evaluator's preferred batch size.
        let alive_count = self.nodes[0].snake_stats.len().max(1);
        let pref = self.evaluator.preferred_leaf_batch_size().max(1);
        let leaf_batch = if pref <= 1 {
            1
        } else {
            (pref / alive_count).max(1)
        };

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
            if max_iters.is_none() && max_duration.is_none() {
                break;
            }
        }

        match self.target_root_stats() {
            Some(st) => {
                let total_visits: f64 =
                    st.visits.iter().map(|&v| v as f64).sum();
                let denom = if total_visits > 0.0 {
                    total_visits
                } else {
                    1.0
                };
                st.dirs
                    .iter()
                    .zip(st.visits.iter())
                    .map(|(&dir, &v)| MovePolicy {
                        dir,
                        p: v as f64 / denom,
                    })
                    .collect()
            }
            None => Vec::new(),
        }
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
            AVOID_DEATH_GET_FOOD, AVOID_HEAD_TO_HEAD_DEATH, MULTI_SNAKE,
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
    fn test_avoid_head_to_head_death() {
        let game_state = get_scenario(AVOID_HEAD_TO_HEAD_DEATH);
        let mut tree = Tree::new(
            MonteCarloConfig::default(),
            game_state.board,
            game_state.you,
        );
        let best_move = dir_to_string(tree.get_best_move());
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
