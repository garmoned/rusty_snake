use std::sync::Arc;

use rand::seq::SliceRandom;
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::{
    fast_board::{FastBoard, FastEndState, MAX_SNAKES},
    models::Board,
    montecarlo::tree::SnakeTracker,
    utils,
};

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

    // Evaluates a batch of `(board, alive_snake_ids)` entries simultaneously.
    // Default flattens all `(board, snake_id)` pairs into a single `evaluate_batch`
    // call so GPU/BLAS neural evaluators run ONE batched forward pass.
    fn evaluate_simultaneous_batch(
        &self,
        items: &[(&Board, &[String])],
    ) -> Vec<Vec<(Vec<MovePolicy>, f32)>> {
        let total: usize = items.iter().map(|(_, ids)| ids.len()).sum();
        if total == 0 {
            return items.iter().map(|_| Vec::new()).collect();
        }
        let mut flat: Vec<(&Board, &str)> = Vec::with_capacity(total);
        for &(board, ids) in items {
            for id in ids {
                flat.push((board, id.as_str()));
            }
        }
        let mut flat_out = self.evaluate_batch(&flat).into_iter();
        let mut grouped = Vec::with_capacity(items.len());
        for &(_, ids) in items {
            let mut per_board = Vec::with_capacity(ids.len());
            for _ in ids {
                per_board.push(flat_out.next().unwrap());
            }
            grouped.push(per_board);
        }
        grouped
    }

    // Evaluates a batch of `(FastBoard, alive_snake_indices)` entries directly on
    // bitboard states without cloning `Board` or `String` IDs.
    // Returns per-board, per-snake `([p_up, p_down, p_left, p_right], value)` tuples.
    fn evaluate_fast_simultaneous_batch(
        &self,
        items: &[(&FastBoard, &[usize])],
        snake_ids: &[String],
    ) -> Vec<Vec<([f32; 4], f32)>> {
        if items.is_empty() {
            return Vec::new();
        }
        let boards: Vec<Board> =
            items.iter().map(|&(fb, _)| fb.to_board(snake_ids)).collect();
        let id_vecs: Vec<Vec<String>> = items
            .iter()
            .map(|&(_, idxs)| {
                idxs.iter()
                    .map(|&i| {
                        snake_ids
                            .get(i)
                            .cloned()
                            .unwrap_or_else(|| format!("snake_{}", i))
                    })
                    .collect()
            })
            .collect();
        let ref_items: Vec<(&Board, &[String])> = boards
            .iter()
            .zip(id_vecs.iter())
            .map(|(b, ids)| (b, ids.as_slice()))
            .collect();
        self.evaluate_simultaneous_batch(&ref_items)
            .into_iter()
            .map(|per_board| {
                per_board
                    .into_iter()
                    .map(|(pol, val)| {
                        let mut probs = [0.0_f32; 4];
                        for mp in pol {
                            if mp.dir == utils::UP {
                                probs[utils::UP_IDX] = mp.p as f32;
                            } else if mp.dir == utils::DOWN {
                                probs[utils::DOWN_IDX] = mp.p as f32;
                            } else if mp.dir == utils::LEFT {
                                probs[utils::LEFT_IDX] = mp.p as f32;
                            } else if mp.dir == utils::RIGHT {
                                probs[utils::RIGHT_IDX] = mp.p as f32;
                            }
                        }
                        (probs, val)
                    })
                    .collect()
            })
            .collect()
    }

    // Preferred leaf batch size for MCTS virtual-loss batching (1 = unbatched).
    fn preferred_leaf_batch_size(&self) -> usize {
        1
    }

    // Whether evaluations of identical board states are deterministic and safe
    // to cache in MCTS's Zobrist transposition table.
    fn is_deterministic(&self) -> bool {
        false
    }
}

// An evaluator which makes random moves to decide the winner.
pub struct RREvaulator {
    #[allow(dead_code)]
    snake_tracker: Arc<SnakeTracker>,
}

impl RREvaulator {
    pub fn new(snake_tracker: Arc<SnakeTracker>) -> Self {
        Self { snake_tracker }
    }

    fn rollout_fast(board: &FastBoard) -> FastEndState {
        const MAX_ROLLOUT_TURNS: usize = 500;
        let mut sim = *board;
        let mut end_state = sim.end_state();
        let mut rng = rand::thread_rng();
        let mut turns = 0;
        let mut moves = [(0usize, 0u8); MAX_SNAKES];

        while !end_state.is_terminal() && turns < MAX_ROLLOUT_TURNS {
            let mut m_cnt = 0;
            for s in 0..sim.num_snakes as usize {
                if !sim.snakes[s].alive {
                    continue;
                }
                let (valid, cnt) = sim.valid_moves(s);
                let dir_idx = if cnt > 0 {
                    valid[rng.gen_range(0..cnt)]
                } else {
                    utils::UP_IDX as u8
                };
                moves[m_cnt] = (s, dir_idx);
                m_cnt += 1;
            }
            end_state = sim.execute_turn(&moves[..m_cnt]);
            turns += 1;
        }
        end_state
    }
}

impl Evaluator for RREvaulator {
    fn predict_winner(&self, board: &Board, _current_snake: &str) -> String {
        if let Some(fast) = FastBoard::try_from_board(board) {
            return match Self::rollout_fast(&fast) {
                FastEndState::Winner(idx) => board
                    .snakes
                    .get(idx as usize)
                    .map(|s| s.id.clone())
                    .unwrap_or_else(|| "Tie".to_string()),
                FastEndState::Tie | FastEndState::Playing => "Tie".to_string(),
            };
        }

        const MAX_ROLLOUT_TURNS: usize = 500;
        let mut board_copy = board.clone();
        let mut end_state = board_copy.get_endstate();
        let mut rng = rand::thread_rng();
        let mut turns = 0;

        while !end_state.is_terminal() && turns < MAX_ROLLOUT_TURNS {
            let mut chosen: Vec<(String, (i32, i32))> =
                Vec::with_capacity(board_copy.snakes.len());
            for snake in &board_copy.snakes {
                if snake.is_eliminated() {
                    continue;
                }
                let valid = board_copy.get_valid_moves_simultaneous(&snake.id);
                let dir = valid.choose(&mut rng).copied().unwrap_or(utils::UP);
                chosen.push((snake.id.clone(), dir));
            }
            let move_refs: Vec<(&str, (i32, i32))> = chosen
                .iter()
                .map(|(id, dir)| (id.as_str(), *dir))
                .collect();
            end_state = board_copy.execute_turn(&move_refs);
            turns += 1;
        }
        match end_state {
            crate::board::EndState::Winner(winner) => winner,
            crate::board::EndState::Tie => "Tie".to_string(),
            crate::board::EndState::Playing => "Tie".to_string(),
        }
    }

    fn evaluate_simultaneous_batch(
        &self,
        items: &[(&Board, &[String])],
    ) -> Vec<Vec<(Vec<MovePolicy>, f32)>> {
        items
            .iter()
            .map(|&(board, ids)| {
                let first = ids.first().map(|s| s.as_str()).unwrap_or("");
                let winner = self.predict_winner(board, first);
                let uniform = self.predict_best_moves(board, first);
                ids.iter()
                    .map(|id| {
                        let v = if winner == *id {
                            1.0
                        } else if winner == "Tie" {
                            0.0
                        } else {
                            -1.0
                        };
                        (uniform.clone(), v)
                    })
                    .collect()
            })
            .collect()
    }

    fn evaluate_fast_simultaneous_batch(
        &self,
        items: &[(&FastBoard, &[usize])],
        _snake_ids: &[String],
    ) -> Vec<Vec<([f32; 4], f32)>> {
        const UNIFORM: [f32; 4] = [0.25, 0.25, 0.25, 0.25];
        items
            .iter()
            .map(|&(fb, idxs)| {
                let end = Self::rollout_fast(fb);
                idxs.iter()
                    .map(|&s_idx| {
                        let v = match end {
                            FastEndState::Winner(w) if w as usize == s_idx => {
                                1.0
                            }
                            FastEndState::Winner(_) => -1.0,
                            FastEndState::Tie | FastEndState::Playing => 0.0,
                        };
                        (UNIFORM, v)
                    })
                    .collect()
            })
            .collect()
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
