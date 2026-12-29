use super::tree::{Dir, SnakeTracker};
use crate::board::EndState;
use crate::models::Board;
use crate::montecarlo::evaulator::MovePolicy;

/// Outcome propagated from a leaf back to the root.
pub(crate) enum BackpropOutcome {
    /// Terminal win: `winner` receives +1.0, all other snakes receive -1.0.
    Winner(String),
    /// Terminal tie: all snakes receive 0.0.
    Tie,
    /// Non-terminal heuristic/NN value from `snake_id`'s perspective in [-1, 1].
    Value { snake_id: String, value: f64 },
}

#[derive(Clone)]
pub(crate) struct NodeState {
    pub(crate) parent: Option<usize>,
    pub(crate) children: Vec<usize>,
    pub(crate) board_state: Board,

    // The snake who is about to make a move.
    pub(crate) current_snake: String,

    // The snake who took the move that led to this node.
    pub(crate) moved_snake: String,

    // The direction just moved in.
    pub(crate) taken_dir: Dir,

    pub(crate) sims: i32,

    pub(crate) policy_pred: f64,

    // Cached terminal state if this node is terminal.
    pub(crate) terminal_state: Option<EndState>,

    // The total accumulated value for the snake that took a move
    // to reach this board state.
    pub(crate) accumulated_v: f64,
}

impl NodeState {
    pub(crate) const C: f64 = 2.0;

    pub fn new_root(board_state: Board, current_snake: String, prev_snake: String) -> Self {
        NodeState {
            parent: None,
            children: Vec::new(),
            board_state,
            current_snake,
            moved_snake: prev_snake,
            taken_dir: (1, 0),
            sims: 0,
            policy_pred: 1.0,
            terminal_state: None,
            accumulated_v: 0.0,
        }
    }

    pub fn new_child(
        parent: usize,
        board_state: Board,
        current_snake: String,
        moved_snake: String,
        taken_dir: Dir,
        policy_pred: f64,
    ) -> Self {
        NodeState {
            parent: Some(parent),
            children: Vec::new(),
            board_state,
            current_snake,
            moved_snake,
            taken_dir,
            sims: 0,
            policy_pred,
            terminal_state: None,
            accumulated_v: 0.0,
        }
    }

    pub fn policy_per_move(policy_vec: &[MovePolicy], dir: (i32, i32)) -> f64 {
        for p in policy_vec {
            if p.dir == dir {
                return p.p;
            }
        }
        0.0
    }

    pub fn apply_outcome(&mut self, outcome: &BackpropOutcome) {
        match outcome {
            BackpropOutcome::Winner(winner) => {
                if self.moved_snake == *winner {
                    self.accumulated_v += 1.0;
                } else {
                    self.accumulated_v -= 1.0;
                }
            }
            BackpropOutcome::Tie => {}
            BackpropOutcome::Value { snake_id, value } => {
                if self.moved_snake == *snake_id {
                    self.accumulated_v += *value;
                } else {
                    self.accumulated_v -= *value;
                }
            }
        }
        self.sims += 1;
    }

    pub fn sims(&self) -> f64 {
        self.sims as f64
    }

    /// PUCT selection value (AlphaZero-style) with terminal-node pruning.
    pub fn utc_val(&self, parent_sims: f64, _snake_tracker: &SnakeTracker) -> f64 {
        if let Some(ref terminal) = self.terminal_state {
            return match terminal {
                EndState::Winner(winner) => {
                    if *winner == self.moved_snake {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    }
                }
                EndState::Tie => f64::NEG_INFINITY,
                EndState::Playing => panic!("should be terminal"),
            };
        }

        let q = if self.sims == 0 {
            0.0
        } else {
            self.accumulated_v / self.sims()
        };
        let discover = NodeState::C
            * self.policy_pred
            * parent_sims.max(1.0).sqrt()
            / (1.0 + self.sims());
        q + discover
    }
}
