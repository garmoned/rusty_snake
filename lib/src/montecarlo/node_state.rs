use super::tree::Dir;
use crate::board::EndState;
use crate::models::Board;
use crate::montecarlo::evaulator::MovePolicy;

/// Outcome values propagated from a leaf back to the root in Simultaneous-Move MCTS.
pub(crate) enum BackpropOutcome {
    /// Terminal win: `winner` receives +1.0, all other snakes receive -1.0.
    Winner(String),
    /// Terminal tie: all snakes receive 0.0.
    Tie,
    /// Non-terminal per-snake values in [-1, 1] for snakes alive at the leaf.
    /// Snakes eliminated before reaching the leaf receive -1.0.
    PerSnake(Vec<(String, f64)>),
}

impl BackpropOutcome {
    pub(crate) fn value_for(&self, snake_id: &str) -> f64 {
        match self {
            BackpropOutcome::Winner(winner) => {
                if winner == snake_id {
                    1.0
                } else {
                    -1.0
                }
            }
            BackpropOutcome::Tie => 0.0,
            BackpropOutcome::PerSnake(values) => {
                for (id, val) in values {
                    if id == snake_id {
                        return *val;
                    }
                }
                // Snake was eliminated along this branch before reaching the leaf.
                -1.0
            }
        }
    }
}

/// Decoupled per-action statistics for a single alive snake at a simultaneous-move node.
#[derive(Clone)]
pub(crate) struct SnakeActionStats {
    pub(crate) snake_id: String,
    pub(crate) dirs: Vec<Dir>,
    pub(crate) priors: Vec<f64>,
    pub(crate) visits: Vec<i32>,
    pub(crate) total_value: Vec<f64>,
}

impl SnakeActionStats {
    pub(crate) fn new(snake_id: String, dirs: Vec<Dir>, priors: Vec<f64>) -> Self {
        let n = dirs.len();
        Self {
            snake_id,
            dirs,
            priors,
            visits: vec![0; n],
            total_value: vec![0.0; n],
        }
    }

    /// Selects an action index using decoupled PUCT (AlphaZero SM-MCTS).
    pub(crate) fn select_action(&self, parent_sims: f64) -> usize {
        let sqrt_parent = parent_sims.max(1.0).sqrt();
        let mut best_idx = 0;
        let mut best_score = f64::NEG_INFINITY;
        for i in 0..self.dirs.len() {
            let n = self.visits[i] as f64;
            let q = if self.visits[i] == 0 {
                0.0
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
    pub(crate) board_state: Board,
    pub(crate) expanded: bool,
    pub(crate) sims: i32,
    pub(crate) terminal_state: Option<EndState>,
    pub(crate) snake_stats: Vec<SnakeActionStats>,
    /// Lazily populated `(packed_joint_action_key, child_node_idx)` table.
    pub(crate) children: Vec<(u64, usize)>,
}

impl NodeState {
    pub(crate) const C: f64 = 1.5;

    pub(crate) fn new(board_state: Board, terminal_state: Option<EndState>) -> Self {
        Self {
            board_state,
            expanded: false,
            sims: 0,
            terminal_state,
            snake_stats: Vec::new(),
            children: Vec::new(),
        }
    }

    pub(crate) fn policy_per_move(policy_vec: &[MovePolicy], dir: (i32, i32)) -> f64 {
        for p in policy_vec {
            if p.dir == dir {
                return p.p;
            }
        }
        0.0
    }

    pub(crate) fn alive_snake_ids(&self) -> Vec<String> {
        self.board_state
            .snakes
            .iter()
            .filter(|s| !s.is_eliminated())
            .map(|s| s.id.clone())
            .collect()
    }
}
