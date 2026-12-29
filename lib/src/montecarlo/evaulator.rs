use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{models::Board, montecarlo::tree::SnakeTracker};

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct MovePolicy {
    // Direction to be moved.
    pub dir: (i32, i32),
    // The probability that this move should be taken.
    pub p: f64,
}

// Evaluates who will win from a given board state.
pub trait Evaluator: Send + Sync {
    // Given a board state and id of player about to move
    // predicts the most likely winner of the game.
    fn predict_winner(&self, board: &Board, current_snake: &str) -> String;

    // Predicts the value of the board for the given snake as if the snake is
    // next to move.
    fn predict_value(
        &self,
        board: &Board,
        target_snake: &str,
        current_snake: &str,
    ) -> f32;

    // Predicts the best moves to be played by the player about to move.
    fn predict_best_moves(
        &self,
        board: &Board,
        current_snake: &str,
    ) -> Vec<MovePolicy>;

    // Evaluates both policy priors and state value from `current_snake`'s
    // perspective in a single pass where supported.
    fn evaluate(
        &self,
        board: &Board,
        current_snake: &str,
    ) -> (Vec<MovePolicy>, f32) {
        let policy = self.predict_best_moves(board, current_snake);
        let value = self.predict_value(board, current_snake, current_snake);
        (policy, value)
    }

    // Evaluates a batch of `(board, current_snake)` pairs in a single forward pass
    // where supported (e.g. GPU neural evaluators).
    fn evaluate_batch(
        &self,
        items: &[(&Board, &str)],
    ) -> Vec<(Vec<MovePolicy>, f32)> {
        items
            .iter()
            .map(|&(board, snake)| self.evaluate(board, snake))
            .collect()
    }

    // Preferred leaf batch size for MCTS virtual-loss batching (1 = unbatched).
    fn preferred_leaf_batch_size(&self) -> usize {
        1
    }
}

// An evaluator which makes random moves to decide the winner.
pub struct RREvaulator {
    snake_tracker: Arc<SnakeTracker>,
}

impl RREvaulator {
    pub fn new(snake_tracker: Arc<SnakeTracker>) -> Self {
        Self { snake_tracker }
    }
}

impl Evaluator for RREvaulator {
    fn predict_winner(&self, board: &Board, current_snake: &str) -> String {
        const MAX_ROLLOUT_STEPS: usize = 1000;
        let mut board_copy = board.clone();
        let mut end_state = board_copy.get_endstate();
        let mut current_snake = current_snake;
        let mut steps = 0;

        while !end_state.is_terminal() && steps < MAX_ROLLOUT_STEPS {
            if !board_copy.get_snake(current_snake).is_eliminated() {
                board_copy.execute_random_move(current_snake);
                end_state = board_copy.get_endstate();
            }
            current_snake = self.snake_tracker.get_next_snake(current_snake);
            steps += 1;
        }
        match end_state {
            crate::board::EndState::Winner(winner) => winner,
            crate::board::EndState::Tie => "Tie".to_string(),
            crate::board::EndState::Playing => "Tie".to_string(),
        }
    }

    fn predict_value(
        &self,
        board: &Board,
        target_snake: &str,
        current_snake: &str,
    ) -> f32 {
        let winner = self.predict_winner(board, current_snake);
        if winner == target_snake {
            1.0
        } else if winner == "Tie" {
            0.0
        } else {
            -1.0
        }
    }

    fn predict_best_moves(&self, _: &Board, _: &str) -> Vec<MovePolicy> {
        // Return a normalized uniform distribution of moves.
        vec![
            MovePolicy {
                dir: (1, 0),
                p: 0.25,
            },
            MovePolicy {
                dir: (0, 1),
                p: 0.25,
            },
            MovePolicy {
                dir: (-1, 0),
                p: 0.25,
            },
            MovePolicy {
                dir: (0, -1),
                p: 0.25,
            },
        ]
    }
}
