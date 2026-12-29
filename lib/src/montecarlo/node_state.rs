use crate::fast_board::{FastBoard, FastEndState, MAX_SNAKES};

/// Outcome values propagated from a leaf back to the root in Simultaneous-Move MCTS.
/// Stored inline with zero heap allocations.
pub(crate) enum BackpropOutcome {
    /// Terminal win: `winner` index receives +1.0, all other snakes receive -1.0.
    Winner(u8),
    /// Terminal tie with zero-sum contempt: `target_idx` receives `-contempt`,
    /// opponents receive `+contempt`. This discourages coin-flip equal-length
    /// H2H ties in even/winning positions while still preferring a tie over a loss.
    Tie { target_idx: usize, contempt: f64 },
    /// Non-terminal per-snake values in [-1, 1] for snakes alive at the leaf.
    /// Snakes eliminated before reaching the leaf receive -1.0.
    PerSnake {
        values: [(usize, f64); MAX_SNAKES],
        len: usize,
    },
}

impl BackpropOutcome {
    #[inline]
    pub(crate) fn value_for(&self, snake_idx: usize) -> f64 {
        match self {
            BackpropOutcome::Winner(winner) => {
                if *winner as usize == snake_idx {
                    1.0
                } else {
                    -1.0
                }
            }
            BackpropOutcome::Tie {
                target_idx,
                contempt,
            } => {
                if snake_idx == *target_idx {
                    -*contempt
                } else {
                    *contempt
                }
            }
            BackpropOutcome::PerSnake { values, len } => {
                for &(idx, val) in &values[..*len] {
                    if idx == snake_idx {
                        return val;
                    }
                }
                // Snake was eliminated along this branch before reaching the leaf.
                -1.0
            }
        }
    }
}

/// Decoupled per-action statistics for a single alive snake at a simultaneous-move node.
/// Stored completely inline (at most 4 actions) with zero heap allocations.
#[derive(Clone)]
pub(crate) struct SnakeActionStats {
    pub(crate) snake_idx: usize,
    pub(crate) dir_idxs: [u8; 4],
    pub(crate) priors: [f64; 4],
    pub(crate) visits: [i32; 4],
    pub(crate) total_value: [f64; 4],
    pub(crate) num_actions: usize,
}

impl SnakeActionStats {
    pub(crate) fn new(
        snake_idx: usize,
        dir_idxs: [u8; 4],
        priors: [f64; 4],
        num_actions: usize,
    ) -> Self {
        Self {
            snake_idx,
            dir_idxs,
            priors,
            visits: [0; 4],
            total_value: [0.0; 4],
            num_actions,
        }
    }

    /// Selects an action slot `0..num_actions` using decoupled PUCT with
    /// KataGo-style First Play Urgency (FPU):
    /// `fpu = clamp(parent_q - fpu_reduction * sqrt(visited_policy), -1, 1)`.
    #[inline]
    pub(crate) fn select_action(
        &self,
        parent_sims: f64,
        fpu_reduction: f64,
    ) -> usize {
        let sqrt_parent = parent_sims.max(1.0).sqrt();

        // Compute empirical parent Q and visited prior mass for FPU.
        let mut total_n: i32 = 0;
        let mut total_v: f64 = 0.0;
        let mut visited_prior: f64 = 0.0;
        for i in 0..self.num_actions {
            if self.visits[i] > 0 {
                total_n += self.visits[i];
                total_v += self.total_value[i];
                visited_prior += self.priors[i];
            }
        }
        let fpu_q = if total_n > 0 && fpu_reduction > 0.0 {
            let parent_q = total_v / total_n as f64;
            (parent_q - fpu_reduction * visited_prior.clamp(0.0, 1.0).sqrt())
                .clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let mut best_idx = 0;
        let mut best_score = f64::NEG_INFINITY;
        for i in 0..self.num_actions {
            let n = self.visits[i] as f64;
            let q = if self.visits[i] == 0 {
                fpu_q
            } else {
                self.total_value[i] / n
            };
            let u = NodeState::C * self.priors[i] * sqrt_parent / (1.0 + n);
            let score = q + u;
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        best_idx
    }
}

/// A synchronized start-of-turn Battlesnake board node in Simultaneous-Move MCTS.
#[derive(Clone)]
pub(crate) struct NodeState {
    pub(crate) board: FastBoard,
    pub(crate) zobrist: u64,
    pub(crate) expanded: bool,
    pub(crate) sims: i32,
    pub(crate) terminal_state: Option<FastEndState>,
    pub(crate) snake_stats: Vec<SnakeActionStats>,
    /// Lazily populated `(packed_joint_action_key, child_node_idx)` table.
    pub(crate) children: Vec<(u64, usize)>,
}

impl NodeState {
    pub(crate) const C: f64 = 1.5;

    pub(crate) fn new(board: FastBoard, terminal_state: Option<FastEndState>) -> Self {
        let zobrist = board.zobrist_hash();
        Self {
            board,
            zobrist,
            expanded: false,
            sims: 0,
            terminal_state,
            snake_stats: Vec::new(),
            children: Vec::new(),
        }
    }

    pub(crate) fn alive_snake_indices(&self) -> ([usize; MAX_SNAKES], usize) {
        let mut out = [0usize; MAX_SNAKES];
        let mut cnt = 0;
        for i in 0..self.board.num_snakes as usize {
            if self.board.snakes[i].alive {
                out[cnt] = i;
                cnt += 1;
            }
        }
        (out, cnt)
    }
}
