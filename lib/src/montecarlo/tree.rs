use rand::RngExt;
use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
    time::{Duration, Instant},
};

use crate::{
    config::MonteCarloConfig,
    fast_board::{idx_to_dir, FastBoard, FastEndState, MAX_SNAKES},
    models::{Battlesnake, Board},
    montecarlo::{
        evaulator::{Evaluator, MovePolicy, RREvaulator},
        nn_evaluator::NNEvaulator,
    },
    utils::{self},
};

use super::node_state::{BackpropOutcome, NodeState, SnakeActionStats};

pub type Dir = (i32, i32);

const MAX_EVAL_CACHE_ENTRIES: usize = 32_768;

#[derive(Clone)]
struct CachedEval {
    board: FastBoard,
    /// Per-snake-index evaluation `([p_up, p_down, p_left, p_right], value)`.
    per_snake: [([f32; 4], f32); MAX_SNAKES],
    alive_mask: u8,
}

/// Simultaneous-Move Monte Carlo Tree Search (Decoupled PUCT) backed by a `Copy`
/// bitboard `FastBoard`, Zobrist evaluation cache, and cross-turn subtree reuse.
pub struct Tree {
    nodes: Vec<NodeState>,
    snake_ids: Vec<String>,
    target_snake_idx: usize,
    evaluator: Arc<dyn Evaluator>,
    eval_cache: HashMap<u64, CachedEval>,
    cache_hits: u64,
    cache_misses: u64,
    iterations: i64,
    max_duration: u64,
    temperature: f64,
    exploration_noise: f64,
    tie_contempt: f64,
    fpu_reduction: f64,
    root_trap_guard: bool,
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
        utils::fix_snake_order(&mut starting_board, starting_snake);
        let snake_ids: Vec<String> = starting_board
            .snakes
            .iter()
            .map(|s| s.id.clone())
            .collect();
        let fast_board = FastBoard::try_from_board(&starting_board)
            .expect("Board exceeds FastBoard limits (max 128 cells, 8 snakes)");
        let end_state = fast_board.end_state();
        let terminal = if end_state.is_terminal() {
            Some(end_state)
        } else {
            None
        };
        let root = NodeState::new(fast_board, terminal);
        let capacity = if config.iterations > 0 {
            (config.iterations as usize).min(16_384)
        } else {
            1024
        };
        let mut nodes = Vec::with_capacity(capacity);
        nodes.push(root);
        Self {
            nodes,
            snake_ids,
            target_snake_idx: 0,
            evaluator,
            eval_cache: HashMap::new(),
            cache_hits: 0,
            cache_misses: 0,
            iterations: config.iterations,
            max_duration: config.max_duration,
            temperature: config.temperature,
            exploration_noise: config.exploration_noise,
            tie_contempt: utils::read_env("MCTS_TIE_CONTEMPT", 0.25_f64)
                .clamp(0.0, 0.9),
            fpu_reduction: utils::read_env("MCTS_FPU_REDUCTION", 0.0_f64)
                .clamp(0.0, 1.0),
            root_trap_guard: utils::read_env("MCTS_ROOT_TRAP_GUARD", 0usize) != 0,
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

    /// Updates the wall-clock search budget (e.g. from `game.timeout`).
    pub fn set_max_duration(&mut self, max_duration_ms: u64) {
        self.max_duration = max_duration_ms;
    }

    /// Sets the zero-sum tie contempt penalty in `[0.0, 0.9]`.
    pub fn set_tie_contempt(&mut self, contempt: f64) {
        self.tie_contempt = contempt.clamp(0.0, 0.9);
    }

    /// Sets the internal-node First Play Urgency (FPU) reduction in `[0.0, 1.0]`.
    pub fn set_fpu_reduction(&mut self, fpu_reduction: f64) {
        self.fpu_reduction = fpu_reduction.clamp(0.0, 1.0);
    }

    /// Enables or disables the root time-aware space trap prior guard.
    pub fn set_root_trap_guard(&mut self, enabled: bool) {
        self.root_trap_guard = enabled;
    }

    /// Softly down-weights root moves for `snake_idx` that collapse time-aware
    /// parity-adjusted reachable space below the snake's own length while a
    /// safer move exists. Never bans any move (only scales prior down to >= 2%)
    /// so MCTS can still choose a smaller pocket if open moves lose H2H.
    fn apply_root_trap_guard(
        board: &FastBoard,
        snake_idx: usize,
        valid_dirs: &[u8; 4],
        count: usize,
        priors: &mut [f64; 4],
    ) {
        if count <= 1 || snake_idx >= board.num_snakes as usize {
            return;
        }
        let my_len = board.snakes[snake_idx].len as u32;
        if my_len < 3 {
            return;
        }

        let mut spaces = [0u32; 4];
        let mut max_space: u32 = 0;
        for i in 0..count {
            let mut stepped = *board;
            stepped.execute_turn(&[(snake_idx, valid_dirs[i])]);
            if !stepped.snakes[snake_idx].alive {
                spaces[i] = 0;
                continue;
            }
            let new_head = stepped.snakes[snake_idx].head();
            if (new_head as usize) >= 128 {
                spaces[i] = 0;
                continue;
            }
            let sched = stepped.vacate_schedule();
            let (_dist, reachable) =
                stepped.time_aware_bfs(1u128 << new_head, &sched);
            let eff = stepped.parity_effective_space(reachable, new_head);
            spaces[i] = eff;
            if eff > max_space {
                max_space = eff;
            }
        }

        // Only adjust if there is a meaningful space contrast among legal moves.
        if max_space == 0 {
            return;
        }
        let safe_threshold = my_len.min(max_space);
        let has_tight_move = (0..count).any(|i| spaces[i] < safe_threshold);
        if !has_tight_move {
            return;
        }

        let mut sum = 0.0_f64;
        for i in 0..count {
            let sp = spaces[i];
            let factor = if sp >= safe_threshold {
                1.0
            } else if sp == 0 {
                0.02
            } else {
                let r = sp as f64 / safe_threshold as f64;
                0.08 + 0.92 * r * r
            };
            priors[i] *= factor;
            sum += priors[i];
        }
        if sum > 0.0 {
            for i in 0..count {
                priors[i] /= sum;
            }
        }
    }

    /// Total simulations accumulated at the current root node.
    pub fn root_sims(&self) -> i32 {
        self.nodes.first().map(|n| n.sims).unwrap_or(0)
    }

    /// Number of Zobrist evaluation cache hits across this tree's lifetime.
    pub fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    /// Number of Zobrist evaluation cache misses across this tree's lifetime.
    pub fn cache_misses(&self) -> u64 {
        self.cache_misses
    }

    /// Advances the tree to `next_board` for the next turn of the same game.
    ///
    /// If `next_board` matches an existing direct child of the current root
    /// (verified via Zobrist hash + exact `FastBoard::matches_state`), re-roots
    /// and compacts that subtree so all accumulated visits, Q-values, and
    /// Zobrist evaluations carry over. Returns `true` on subtree hit.
    pub fn advance_to_board(&mut self, next_board: &Board) -> bool {
        let Some(next_fast) =
            FastBoard::try_from_board_with_order(next_board, &self.snake_ids)
        else {
            self.reset_root_from_board(next_board);
            return false;
        };

        let next_hash = next_fast.zobrist_hash();

        // Already at this exact board state.
        if !self.nodes.is_empty()
            && self.nodes[0].zobrist == next_hash
            && self.nodes[0].board.matches_state(&next_fast)
        {
            return true;
        }

        // Check direct children of current root for an exact match.
        if !self.nodes.is_empty() {
            let matched_child = self.nodes[0]
                .children
                .iter()
                .map(|&(_, child_idx)| child_idx)
                .find(|&child_idx| {
                    let child = &self.nodes[child_idx];
                    child.zobrist == next_hash
                        && child.board.matches_state(&next_fast)
                });

            if let Some(child_idx) = matched_child {
                self.compact_from(child_idx);
                return true;
            }
        }

        // Cache miss (e.g. new food spawned or opponent played an unvisited move).
        // Reset the tree root while retaining bounded Zobrist evaluations.
        let end_state = next_fast.end_state();
        let terminal = if end_state.is_terminal() {
            Some(end_state)
        } else {
            None
        };
        self.nodes.clear();
        self.nodes.push(NodeState::new(next_fast, terminal));
        false
    }

    fn reset_root_from_board(&mut self, next_board: &Board) {
        let target_id = self
            .snake_ids
            .get(self.target_snake_idx)
            .cloned()
            .unwrap_or_default();
        let mut board_ordered = next_board.clone();
        if let Some(target_snake) =
            board_ordered.snakes.iter().find(|s| s.id == target_id).cloned()
        {
            utils::fix_snake_order(&mut board_ordered, target_snake);
        }
        self.snake_ids = board_ordered
            .snakes
            .iter()
            .map(|s| s.id.clone())
            .collect();
        self.target_snake_idx = 0;
        if let Some(fast) = FastBoard::try_from_board(&board_ordered) {
            let end_state = fast.end_state();
            let terminal = if end_state.is_terminal() {
                Some(end_state)
            } else {
                None
            };
            self.nodes.clear();
            self.nodes.push(NodeState::new(fast, terminal));
        }
        self.eval_cache.clear();
    }

    /// Re-roots the arena at `new_root`, compacting only reachable nodes so memory
    /// stays bounded over long games.
    fn compact_from(&mut self, new_root: usize) {
        let old_len = self.nodes.len();
        let mut old_to_new = vec![usize::MAX; old_len];
        let mut order: Vec<usize> = Vec::new();
        let mut q = VecDeque::new();

        old_to_new[new_root] = 0;
        order.push(new_root);
        q.push_back(new_root);

        while let Some(old_idx) = q.pop_front() {
            for &(_, child_old) in &self.nodes[old_idx].children {
                if old_to_new[child_old] == usize::MAX {
                    old_to_new[child_old] = order.len();
                    order.push(child_old);
                    q.push_back(child_old);
                }
            }
        }

        let mut old_nodes = std::mem::take(&mut self.nodes);
        let dummy = NodeState::new(old_nodes[new_root].board, None);
        let mut new_nodes = Vec::with_capacity(order.len());

        for old_idx in order {
            let mut node = std::mem::replace(&mut old_nodes[old_idx], dummy.clone());
            for (_, child_ref) in &mut node.children {
                *child_ref = old_to_new[*child_ref];
            }
            new_nodes.push(node);
        }

        self.nodes = new_nodes;
    }

    fn lookup_cached_eval(
        &mut self,
        node_idx: usize,
        alive_idxs: &[usize],
    ) -> Option<([([f32; 4], f32); MAX_SNAKES], usize)> {
        if !self.evaluator.is_deterministic() {
            return None;
        }
        let node = &self.nodes[node_idx];
        if let Some(entry) = self.eval_cache.get(&node.zobrist) {
            if entry.board.matches_state(&node.board) {
                let mut out = [([0.0_f32; 4], 0.0_f32); MAX_SNAKES];
                for (slot, &s_idx) in alive_idxs.iter().enumerate() {
                    if (entry.alive_mask & (1u8 << s_idx)) == 0 {
                        return None;
                    }
                    out[slot] = entry.per_snake[s_idx];
                }
                self.cache_hits += 1;
                return Some((out, alive_idxs.len()));
            }
        }
        None
    }

    fn store_cached_eval(
        &mut self,
        board: &FastBoard,
        zobrist: u64,
        alive_idxs: &[usize],
        per_snake_eval: &[([f32; 4], f32)],
    ) {
        if !self.evaluator.is_deterministic() {
            return;
        }
        if self.eval_cache.len() >= MAX_EVAL_CACHE_ENTRIES {
            self.eval_cache.clear();
        }
        let mut per_snake = [([0.0_f32; 4], 0.0_f32); MAX_SNAKES];
        let mut alive_mask = 0u8;
        for (&s_idx, &ev) in alive_idxs.iter().zip(per_snake_eval.iter()) {
            if s_idx < MAX_SNAKES {
                per_snake[s_idx] = ev;
                alive_mask |= 1u8 << s_idx;
            }
        }
        self.eval_cache.insert(
            zobrist,
            CachedEval {
                board: *board,
                per_snake,
                alive_mask,
            },
        );
    }

    fn expand_node_with_policies(
        &mut self,
        node_idx: usize,
        alive_idxs: &[usize],
        policies: &[[f32; 4]],
        add_root_noise: bool,
    ) {
        let mut stats = Vec::with_capacity(alive_idxs.len());
        let board = self.nodes[node_idx].board;

        for (p_idx, (&snake_idx, policy_probs)) in
            alive_idxs.iter().zip(policies.iter()).enumerate()
        {
            let (mut valid_dirs, mut count) = board.valid_moves(snake_idx);
            if count == 0 {
                valid_dirs[0] = utils::UP_IDX as u8;
                count = 1;
            }

            let mut priors = [0.0_f64; 4];
            let mut prior_sum = 0.0_f64;
            for i in 0..count {
                let p = policy_probs[valid_dirs[i] as usize].max(0.0) as f64;
                priors[i] = p;
                prior_sum += p;
            }

            if prior_sum > 0.0 {
                for i in 0..count {
                    priors[i] /= prior_sum;
                }
            } else {
                let uniform = 1.0 / count as f64;
                for i in 0..count {
                    priors[i] = uniform;
                }
            }

            if node_idx == 0
                && snake_idx == self.target_snake_idx
                && self.root_trap_guard
                && count > 1
            {
                Self::apply_root_trap_guard(
                    &board,
                    snake_idx,
                    &valid_dirs,
                    count,
                    &mut priors,
                );
            }

            // Mix Dirichlet(1.0) exploration noise at root for the target snake during self-play.
            if add_root_noise
                && p_idx == 0
                && self.exploration_noise > 0.0
                && count > 1
            {
                let mut rng = rand::rng();
                let mut noise = [0.0_f64; 4];
                let mut noise_sum = 0.0_f64;
                for i in 0..count {
                    let n = -rng.random_range(1e-6_f64..1.0_f64).ln();
                    noise[i] = n;
                    noise_sum += n;
                }
                let eps = self.exploration_noise.clamp(0.0, 1.0);
                for i in 0..count {
                    priors[i] = (1.0 - eps) * priors[i] + eps * (noise[i] / noise_sum);
                }
            }

            stats.push(SnakeActionStats::new(snake_idx, valid_dirs, priors, count));
        }

        self.nodes[node_idx].snake_stats = stats;
        self.nodes[node_idx].expanded = true;
    }

    fn expand_root(&mut self) {
        if self.nodes[0].terminal_state.is_some() {
            return;
        }
        // If this root was reused from the previous turn, keep its warm visit counts.
        if self.nodes[0].expanded {
            return;
        }
        let (alive_arr, alive_cnt) = self.nodes[0].alive_snake_indices();
        if alive_cnt == 0 {
            return;
        }
        let alive_slice = &alive_arr[..alive_cnt];

        if let Some((cached, cnt)) = self.lookup_cached_eval(0, alive_slice) {
            let mut policies = [[0.0_f32; 4]; MAX_SNAKES];
            for i in 0..cnt {
                policies[i] = cached[i].0;
            }
            self.expand_node_with_policies(0, alive_slice, &policies[..cnt], true);
            return;
        }

        let eval_out = {
            let items = [(&self.nodes[0].board, alive_slice)];
            self.evaluator
                .evaluate_fast_simultaneous_batch(&items, &self.snake_ids)
        };
        self.cache_misses += 1;
        let per_snake_eval = &eval_out[0];
        let root_board = self.nodes[0].board;
        let root_hash = self.nodes[0].zobrist;
        self.store_cached_eval(&root_board, root_hash, alive_slice, per_snake_eval);

        let mut policies = [[0.0_f32; 4]; MAX_SNAKES];
        for (i, &(p, _)) in per_snake_eval.iter().enumerate() {
            policies[i] = p;
        }
        self.expand_node_with_policies(
            0,
            alive_slice,
            &policies[..alive_cnt],
            true,
        );
    }

    /// Descends from root using decoupled PUCT for all alive snakes at each node,
    /// lazily creating a child `FastBoard` via `execute_turn` on first visit.
    fn select_leaf(&mut self) -> (usize, Vec<(usize, [u8; MAX_SNAKES], usize)>) {
        let mut path: Vec<(usize, [u8; MAX_SNAKES], usize)> = Vec::new();
        let mut curr = 0;

        loop {
            if self.nodes[curr].terminal_state.is_some()
                || !self.nodes[curr].expanded
            {
                return (curr, path);
            }

            let parent_sims = self.nodes[curr].sims as f64;
            let num_snakes = self.nodes[curr].snake_stats.len();
            // Use gentle FPU at root so close candidate moves still get explored,
            // and full FPU at deeper nodes to focus search on critical lines.
            let fpu_red = if curr == 0 {
                self.fpu_reduction * 0.4
            } else {
                self.fpu_reduction
            };
            let mut chosen = [0u8; MAX_SNAKES];
            let mut key: u64 = 0;
            for p in 0..num_snakes {
                let a = self.nodes[curr].snake_stats[p]
                    .select_action(parent_sims, fpu_red);
                key |= (a as u64) << (2 * p);
                chosen[p] = a as u8;
            }
            path.push((curr, chosen, num_snakes));

            if let Some(&(_, child_idx)) =
                self.nodes[curr].children.iter().find(|&&(k, _)| k == key)
            {
                curr = child_idx;
                continue;
            }

            // Lazily execute the joint simultaneous turn on a Copy FastBoard (zero heap alloc).
            let mut next_board = self.nodes[curr].board;
            let mut moves = [(0usize, 0u8); MAX_SNAKES];
            for p in 0..num_snakes {
                let st = &self.nodes[curr].snake_stats[p];
                moves[p] = (st.snake_idx, st.dir_idxs[chosen[p] as usize]);
            }
            let end_state = next_board.execute_turn(&moves[..num_snakes]);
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
        path: &[(usize, [u8; MAX_SNAKES], usize)],
        delta_sims: i32,
        delta_v: f64,
    ) {
        for &(node_idx, chosen, num_snakes) in path {
            let node = &mut self.nodes[node_idx];
            node.sims += delta_sims;
            for p in 0..num_snakes {
                let a = chosen[p] as usize;
                node.snake_stats[p].visits[a] += delta_sims;
                node.snake_stats[p].total_value[a] += delta_v;
            }
        }
    }

    fn back_prop(
        &mut self,
        path: &[(usize, [u8; MAX_SNAKES], usize)],
        outcome: &BackpropOutcome,
    ) {
        for &(node_idx, chosen, num_snakes) in path {
            let node = &mut self.nodes[node_idx];
            node.sims += 1;
            for p in 0..num_snakes {
                let a = chosen[p] as usize;
                let v = outcome.value_for(node.snake_stats[p].snake_idx);
                node.snake_stats[p].visits[a] += 1;
                node.snake_stats[p].total_value[a] += v;
            }
        }
    }

    fn build_outcome(
        alive_idxs: &[usize],
        raw_values: &[f64],
    ) -> BackpropOutcome {
        let mut values = [(0usize, 0.0_f64); MAX_SNAKES];
        if alive_idxs.len() == 2 {
            // In 2-player zero-sum games, symmetrize the two perspective values
            // to halve variance and enforce exact zero-sum consistency.
            let v0 = 0.5 * (raw_values[0] - raw_values[1]);
            values[0] = (alive_idxs[0], v0);
            values[1] = (alive_idxs[1], -v0);
            BackpropOutcome::PerSnake { values, len: 2 }
        } else {
            let n = alive_idxs.len().min(MAX_SNAKES);
            for i in 0..n {
                values[i] = (alive_idxs[i], raw_values[i]);
            }
            BackpropOutcome::PerSnake { values, len: n }
        }
    }

    /// Selects up to `batch_k` leaves using virtual loss, resolves Zobrist cache
    /// hits immediately, evaluates cache-miss leaves in a single batched call,
    /// expands them, and backpropagates.
    fn expand_tree_batched(&mut self, batch_k: usize) -> i64 {
        let mut pending: Vec<(
            usize,
            [usize; MAX_SNAKES],
            usize,
            Vec<(usize, [u8; MAX_SNAKES], usize)>,
        )> = Vec::with_capacity(batch_k);
        let mut completed: i64 = 0;

        for _ in 0..batch_k.max(1) {
            let (leaf_idx, path) = self.select_leaf();
            if let Some(terminal) = self.nodes[leaf_idx].terminal_state {
                let outcome = match terminal {
                    FastEndState::Winner(winner) => BackpropOutcome::Winner(winner),
                    FastEndState::Tie | FastEndState::Playing => {
                        BackpropOutcome::Tie {
                            target_idx: self.target_snake_idx,
                            contempt: self.tie_contempt,
                        }
                    }
                };
                self.back_prop(&path, &outcome);
                completed += 1;
                continue;
            }

            if pending.iter().any(|(idx, _, _, _)| *idx == leaf_idx) {
                // Already queued in this batch; flush now instead of double-evaluating.
                break;
            }

            let (alive_arr, alive_cnt) = self.nodes[leaf_idx].alive_snake_indices();
            if alive_cnt == 0 {
                self.nodes[leaf_idx].terminal_state = Some(FastEndState::Tie);
                self.back_prop(
                    &path,
                    &BackpropOutcome::Tie {
                        target_idx: self.target_snake_idx,
                        contempt: self.tie_contempt,
                    },
                );
                completed += 1;
                continue;
            }

            // Zobrist evaluation cache check: skip NN forward pass on transpositions!
            if let Some((cached, cnt)) =
                self.lookup_cached_eval(leaf_idx, &alive_arr[..alive_cnt])
            {
                let mut policies = [[0.0_f32; 4]; MAX_SNAKES];
                let mut raw_values = [0.0_f64; MAX_SNAKES];
                for i in 0..cnt {
                    policies[i] = cached[i].0;
                    raw_values[i] = cached[i].1 as f64;
                }
                self.expand_node_with_policies(
                    leaf_idx,
                    &alive_arr[..cnt],
                    &policies[..cnt],
                    false,
                );
                let outcome =
                    Self::build_outcome(&alive_arr[..cnt], &raw_values[..cnt]);
                self.back_prop(&path, &outcome);
                completed += 1;
                continue;
            }

            if batch_k > 1 {
                self.apply_virtual_loss(&path, 1, -1.0);
            }
            pending.push((leaf_idx, alive_arr, alive_cnt, path));
        }

        if !pending.is_empty() {
            let batch_results = {
                let items: Vec<(&FastBoard, &[usize])> = pending
                    .iter()
                    .map(|(idx, arr, cnt, _)| (&self.nodes[*idx].board, &arr[..*cnt]))
                    .collect();
                self.evaluator
                    .evaluate_fast_simultaneous_batch(&items, &self.snake_ids)
            };
            self.cache_misses += pending.len() as u64;

            for ((leaf_idx, alive_arr, alive_cnt, path), per_snake_eval) in
                pending.into_iter().zip(batch_results.into_iter())
            {
                if batch_k > 1 {
                    self.apply_virtual_loss(&path, -1, 1.0);
                }

                let alive_slice = &alive_arr[..alive_cnt];
                let leaf_board = self.nodes[leaf_idx].board;
                let leaf_hash = self.nodes[leaf_idx].zobrist;
                self.store_cached_eval(
                    &leaf_board,
                    leaf_hash,
                    alive_slice,
                    &per_snake_eval,
                );

                let mut policies = [[0.0_f32; 4]; MAX_SNAKES];
                let mut raw_values = [0.0_f64; MAX_SNAKES];
                for (i, &(pol, val)) in per_snake_eval.iter().enumerate() {
                    policies[i] = pol;
                    raw_values[i] = val as f64;
                }

                self.expand_node_with_policies(
                    leaf_idx,
                    alive_slice,
                    &policies[..alive_cnt],
                    false,
                );

                let outcome =
                    Self::build_outcome(alive_slice, &raw_values[..alive_cnt]);
                self.back_prop(&path, &outcome);
                completed += 1;
            }
        }

        completed.max(1)
    }

    fn target_root_stats(&self) -> Option<&SnakeActionStats> {
        self.nodes
            .first()?
            .snake_stats
            .iter()
            .find(|st| st.snake_idx == self.target_snake_idx)
    }

    pub fn get_root_scores(&self) -> Vec<(Dir, i32)> {
        match self.target_root_stats() {
            Some(st) => (0..st.num_actions)
                .map(|i| (idx_to_dir(st.dir_idxs[i]), st.visits[i]))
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
                    (0..st.num_actions).map(|i| st.visits[i] as f64).sum();
                let denom = if total_visits > 0.0 {
                    total_visits
                } else {
                    1.0
                };
                (0..st.num_actions)
                    .map(|i| MovePolicy {
                        dir: idx_to_dir(st.dir_idxs[i]),
                        p: st.visits[i] as f64 / denom,
                    })
                    .collect()
            }
            None => Vec::new(),
        }
    }

    fn select_best_deterministic(&self) -> Option<(i32, i32)> {
        let st = self.target_root_stats()?;
        if st.num_actions == 0 {
            return None;
        }
        let mut best_slot = 0usize;
        let mut best_key = (
            st.visits[0],
            if st.visits[0] > 0 {
                st.total_value[0] / st.visits[0] as f64
            } else {
                f64::NEG_INFINITY
            },
            st.priors[0],
        );
        for i in 1..st.num_actions {
            let key = (
                st.visits[i],
                if st.visits[i] > 0 {
                    st.total_value[i] / st.visits[i] as f64
                } else {
                    f64::NEG_INFINITY
                },
                st.priors[i],
            );
            let better = key.0 > best_key.0
                || (key.0 == best_key.0
                    && (key.1 > best_key.1
                        || (key.1 == best_key.1 && key.2 > best_key.2)));
            if better {
                best_key = key;
                best_slot = i;
            }
        }
        Some(idx_to_dir(st.dir_idxs[best_slot]))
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
                let mut threshold = rand::rng().random_range(0.0..total);
                for (m, w) in policy.iter().zip(weights.iter()) {
                    threshold -= *w;
                    if threshold <= 0.0 {
                        return m.dir;
                    }
                }
            }
        }
        if let Some(dir) = self.select_best_deterministic() {
            return dir;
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
        config::Evaluator as EvaluatorKind,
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

    #[test]
    fn test_subtree_reuse_and_zobrist_cache_across_turns() {
        let game_state = get_board();
        let mut board = game_state.board.clone();
        let you = game_state.you.clone();
        // Align test board with `you` (test_request.json has different coords in `you` vs `board.snakes[0]`).
        utils::fix_snake_order(&mut board, you.clone());
        let cfg = MonteCarloConfig {
            iterations: 80,
            max_duration: 0,
            evaulator: EvaluatorKind::NEURAL,
            temperature: 0.0,
            exploration_noise: 0.0,
        };
        let eval: Arc<dyn Evaluator> = Arc::new(NNEvaulator::new().unwrap());
        let mut tree = Tree::new_with_evaulator(cfg, board.clone(), you, eval);

        let my_move = tree.get_best_move();
        let my_id = board.snakes[0].id.clone();
        let opp_id = board.snakes[1].id.clone();
        let opp_valid = board.get_valid_moves(&opp_id);
        let opp_move = opp_valid[0];

        // Step board one turn without spawning food; tree should match its child subtree!
        board.execute_turn(&[(&my_id, my_move), (&opp_id, opp_move)]);

        let reused = tree.advance_to_board(&board);
        assert!(reused, "expected exact child subtree hit on turn+1");
        let carried_sims = tree.root_sims();
        assert!(carried_sims > 0, "expected non-zero carried simulations");

        // Second search builds on top of carried_sims.
        let _next_move = tree.get_best_move();
        assert!(tree.root_sims() > carried_sims);
    }

    #[test]
    fn test_zobrist_cache_deduplicates_transpositions() {
        // Deterministic dummy evaluator that counts calls.
        struct CountingEval(std::sync::atomic::AtomicUsize);
        impl Evaluator for CountingEval {
            fn predict_winner(&self, _: &Board, s: &str) -> String {
                s.to_string()
            }
            fn predict_value(&self, _: &Board, _: &str, _: &str) -> f32 {
                0.0
            }
            fn predict_best_moves(&self, _: &Board, _: &str) -> Vec<MovePolicy> {
                vec![]
            }
            fn is_deterministic(&self) -> bool {
                true
            }
            fn evaluate_fast_simultaneous_batch(
                &self,
                items: &[(&FastBoard, &[usize])],
                _: &[String],
            ) -> Vec<Vec<([f32; 4], f32)>> {
                self.0.fetch_add(items.len(), std::sync::atomic::Ordering::Relaxed);
                items
                    .iter()
                    .map(|&(_, idxs)| {
                        idxs.iter().map(|_| ([0.25, 0.25, 0.25, 0.25], 0.0)).collect()
                    })
                    .collect()
            }
        }

        let game_state = get_board();
        let eval = Arc::new(CountingEval(std::sync::atomic::AtomicUsize::new(0)));
        let cfg = MonteCarloConfig {
            iterations: 300,
            max_duration: 0,
            evaulator: EvaluatorKind::NEURAL,
            temperature: 0.0,
            exploration_noise: 0.0,
        };
        let mut tree = Tree::new_with_evaulator(
            cfg,
            game_state.board,
            game_state.you,
            eval.clone(),
        );
        tree.get_best_move();
        assert!(
            tree.cache_hits() > 0,
            "expected Zobrist transposition hits during 300-iter grid search"
        );
    }

    #[test]
    fn test_tie_contempt_avoids_equal_length_h2h() {
        use crate::models::Coord;
        // Two equal-length (3) snakes facing each other across (5,5):
        // Snake 0 at (4,5) moving RIGHT hits (5,5); Snake 1 at (6,5) moving LEFT hits (5,5).
        // With neutral evaluator (val=0.0, uniform priors) and tie_contempt=0.35,
        // Snake 0 should avoid stepping into the equal-length H2H square (5,5).
        struct NeutralEval;
        impl Evaluator for NeutralEval {
            fn predict_winner(&self, _: &Board, s: &str) -> String {
                s.to_string()
            }
            fn predict_value(&self, _: &Board, _: &str, _: &str) -> f32 {
                0.0
            }
            fn predict_best_moves(&self, _: &Board, _: &str) -> Vec<MovePolicy> {
                vec![]
            }
            fn is_deterministic(&self) -> bool {
                true
            }
            fn evaluate_fast_simultaneous_batch(
                &self,
                items: &[(&FastBoard, &[usize])],
                _: &[String],
            ) -> Vec<Vec<([f32; 4], f32)>> {
                items
                    .iter()
                    .map(|&(_, idxs)| {
                        idxs.iter().map(|_| ([0.25, 0.25, 0.25, 0.25], 0.0)).collect()
                    })
                    .collect()
            }
        }

        let mut board = get_board().board;
        board.food.clear();
        board.snakes[0].head = Coord { x: 4, y: 5 };
        board.snakes[0].body = vec![
            Coord { x: 4, y: 5 },
            Coord { x: 3, y: 5 },
            Coord { x: 2, y: 5 },
        ];
        board.snakes[0].length = 3;
        board.snakes[0].health = 100;
        board.snakes[0].eliminated_cause = None;

        board.snakes[1].head = Coord { x: 6, y: 5 };
        board.snakes[1].body = vec![
            Coord { x: 6, y: 5 },
            Coord { x: 7, y: 5 },
            Coord { x: 8, y: 5 },
        ];
        board.snakes[1].length = 3;
        board.snakes[1].health = 100;
        board.snakes[1].eliminated_cause = None;

        let you = board.snakes[0].clone();
        let cfg = MonteCarloConfig {
            iterations: 200,
            max_duration: 0,
            evaulator: EvaluatorKind::NEURAL,
            temperature: 0.0,
            exploration_noise: 0.0,
        };
        let mut tree =
            Tree::new_with_evaulator(cfg, board, you, Arc::new(NeutralEval));
        tree.set_tie_contempt(0.25);
        let chosen = tree.get_best_move();
        assert_ne!(
            chosen,
            utils::RIGHT,
            "with tie contempt, equal-length snake should avoid contested H2H tile (5,5)"
        );
    }

    #[test]
    fn test_valid_moves_blocks_adjacent_rival_head_and_breaks_visit_ties_by_q() {
        use crate::models::Coord;

        // Adjacent heads: Snake 0 at (8,5) (len 5), Snake 1 at (9,5) (len 3).
        // Even though Snake 0 is longer, moving RIGHT onto (9,5) hits Snake 1's
        // post-move neck and is guaranteed fatal in simultaneous Battlesnake.
        let mut board = get_board().board;
        board.food.clear();
        board.snakes[0].head = Coord { x: 8, y: 5 };
        board.snakes[0].body = vec![
            Coord { x: 8, y: 5 },
            Coord { x: 7, y: 5 },
            Coord { x: 6, y: 5 },
            Coord { x: 5, y: 5 },
            Coord { x: 4, y: 5 },
        ];
        board.snakes[0].length = 5;
        board.snakes[0].health = 100;
        board.snakes[0].eliminated_cause = None;

        board.snakes[1].head = Coord { x: 9, y: 5 };
        board.snakes[1].body = vec![
            Coord { x: 9, y: 5 },
            Coord { x: 9, y: 4 },
            Coord { x: 8, y: 4 },
        ];
        board.snakes[1].length = 3;
        board.snakes[1].health = 100;
        board.snakes[1].eliminated_cause = None;

        let fast = FastBoard::try_from_board(&board).unwrap();
        let (dirs, cnt) = fast.valid_moves(0);
        let valid: Vec<(i32, i32)> =
            dirs[..cnt].iter().map(|&d| idx_to_dir(d)).collect();
        assert!(
            !valid.contains(&utils::RIGHT),
            "valid_moves must exclude stepping onto adjacent rival head (9,5): {:?}",
            valid
        );
        assert_eq!(
            valid,
            board.get_valid_moves_simultaneous(&board.snakes[0].id)
        );

        // Verify deterministic visit-tie breaking prefers higher Q-value (not last slot).
        let you = board.snakes[0].clone();
        let cfg = MonteCarloConfig {
            iterations: 1,
            max_duration: 0,
            evaulator: EvaluatorKind::NEURAL,
            temperature: 0.0,
            exploration_noise: 0.0,
        };
        let mut tree = Tree::new_with_evaulator(
            cfg,
            board,
            you,
            Arc::new(NNEvaulator::new().unwrap()),
        );
        tree.nodes[0].expanded = true;
        tree.nodes[0].snake_stats = vec![SnakeActionStats {
            snake_idx: 0,
            dir_idxs: [utils::UP_IDX as u8, utils::DOWN_IDX as u8, 0, 0],
            priors: [0.6, 0.4, 0.0, 0.0],
            visits: [10, 10, 0, 0],
            total_value: [4.0, -3.0, 0.0, 0.0],
            num_actions: 2,
        }];
        assert_eq!(
            tree.select_best_deterministic(),
            Some(utils::UP),
            "visit tie (10 vs 10) must break by higher Q-value (+0.4 vs -0.3)"
        );
    }

    #[test]
    fn test_fpu_and_root_trap_guard() {
        use crate::models::Coord;

        // 1) FPU test: in a losing node (parent_q = -0.60), a tiny-prior unvisited
        // action should NOT outscore the visited -0.60 line via fake 0.0 Q-value.
        let st = SnakeActionStats {
            snake_idx: 0,
            dir_idxs: [utils::UP_IDX as u8, utils::DOWN_IDX as u8, 0, 0],
            priors: [0.95, 0.05, 0.0, 0.0],
            visits: [10, 0, 0, 0],
            total_value: [-6.0, 0.0, 0.0, 0.0],
            num_actions: 2,
        };
        assert_eq!(
            st.select_action(10.0, 0.25),
            0,
            "with FPU, losing node must keep focusing on high-prior line instead of 0.05 junk move"
        );

        // 2) Root trap guard test: Snake 0 (len 7) at (1,1) surrounded on right/down
        // can step LEFT into 1-cell dead-end pocket (0,1) -> (0,0) (eff_space=1)
        // OR UP into wide-open board (1,2). Root trap guard must strongly favor UP.
        let mut board = get_board().board;
        board.food.clear();
        board.snakes[0].head = Coord { x: 1, y: 1 };
        board.snakes[0].body = vec![
            Coord { x: 1, y: 1 },
            Coord { x: 2, y: 1 },
            Coord { x: 2, y: 0 },
            Coord { x: 3, y: 0 },
            Coord { x: 4, y: 0 },
            Coord { x: 5, y: 0 },
            Coord { x: 6, y: 0 },
        ];
        board.snakes[0].length = 7;
        board.snakes[0].health = 100;
        board.snakes[0].eliminated_cause = None;

        // Place enemy body along (0,2), (0,3), (1,0) so LEFT enters a tiny 2-cell dead end.
        board.snakes[1].head = Coord { x: 0, y: 2 };
        board.snakes[1].body = vec![
            Coord { x: 0, y: 2 },
            Coord { x: 0, y: 3 },
            Coord { x: 0, y: 4 },
            Coord { x: 1, y: 4 },
            Coord { x: 2, y: 4 },
        ];
        board.snakes[1].length = 5;
        board.snakes[1].health = 100;
        board.snakes[1].eliminated_cause = None;

        let fast = FastBoard::try_from_board(&board).unwrap();
        let (valid_dirs, cnt) = fast.valid_moves(0);
        let mut priors = [0.0; 4];
        for i in 0..cnt {
            priors[i] = 1.0 / cnt as f64;
        }
        Tree::apply_root_trap_guard(&fast, 0, &valid_dirs, cnt, &mut priors);

        let up_slot = (0..cnt)
            .find(|&i| valid_dirs[i] == utils::UP_IDX as u8)
            .expect("UP should be valid");
        let left_slot = (0..cnt)
            .find(|&i| valid_dirs[i] == utils::LEFT_IDX as u8)
            .expect("LEFT should be valid");
        assert!(
            priors[up_slot] > priors[left_slot] * 3.0,
            "root trap guard should heavily favor open UP ({:.3}) over pocket LEFT ({:.3})",
            priors[up_slot],
            priors[left_slot]
        );
    }
}
