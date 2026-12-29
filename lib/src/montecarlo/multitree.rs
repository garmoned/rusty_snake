use std::collections::HashMap;
use std::ops::Add;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use crate::{
    config::{Evaluator as EvaluatorKind, MonteCarloConfig},
    models::{Battlesnake, Board},
    montecarlo::{
        evaulator::{Evaluator, RREvaulator},
        nn_evaluator::NNEvaulator,
        tree::SnakeTracker,
    },
    utils,
};

use super::tree::{Dir, Tree};

pub struct Multitree {
    num_trees: usize,
    config: MonteCarloConfig,
    starting_board: Board,
    starting_snake: Battlesnake,
    evaluator: Option<Arc<dyn Evaluator>>,
}

impl Multitree {
    pub fn default_num_trees(config: &MonteCarloConfig) -> usize {
        // Neural MCTS already batches leaves and saturates CPU/GPU cores within a
        // single deep tree; default to 1 tree for neural (unless NUM_TREES is set)
        // and 10 trees for random rollouts.
        let default = match config.evaulator {
            EvaluatorKind::NEURAL => 1,
            EvaluatorKind::RANDOM => 10,
        };
        utils::read_env("NUM_TREES", default).max(1)
    }

    pub fn new(
        config: MonteCarloConfig,
        starting_board: Board,
        starting_snake: Battlesnake,
    ) -> Self {
        let num_trees = Self::default_num_trees(&config);
        Self {
            num_trees,
            config,
            starting_board,
            starting_snake,
            evaluator: None,
        }
    }

    pub fn new_with_evaluator(
        config: MonteCarloConfig,
        starting_board: Board,
        starting_snake: Battlesnake,
        evaluator: Arc<dyn Evaluator>,
    ) -> Self {
        let num_trees = Self::default_num_trees(&config);
        Self {
            num_trees,
            config,
            starting_board,
            starting_snake,
            evaluator: Some(evaluator),
        }
    }

    fn resolve_evaluator(&self) -> Arc<dyn Evaluator> {
        if let Some(ref eval) = self.evaluator {
            return eval.clone();
        }
        match self.config.evaulator {
            EvaluatorKind::RANDOM => {
                let mut ordered = self.starting_board.clone();
                utils::fix_snake_order(
                    &mut ordered,
                    self.starting_snake.clone(),
                );
                Arc::new(RREvaulator::new(Arc::new(SnakeTracker::new(
                    &ordered,
                ))))
            }
            EvaluatorKind::NEURAL => {
                let nn = NNEvaulator::new().unwrap();
                let weight_path = std::env::var("MODEL_PATH")
                    .unwrap_or_else(|_| "./data/models/basic.safetensor".to_string());
                if std::path::Path::new(&weight_path).exists() {
                    nn.load_weights(&weight_path).unwrap();
                }
                Arc::new(nn)
            }
        }
    }

    pub fn get_best_move(&mut self) -> (i32, i32) {
        let start_time = Instant::now();
        let evaluator = self.resolve_evaluator();

        if self.num_trees <= 1 {
            let mut tree = Tree::new_with_evaulator(
                self.config.clone(),
                self.starting_board.clone(),
                self.starting_snake.clone(),
                evaluator,
            );
            return tree.get_best_move_with_start_time(start_time);
        }

        // Use scoped OS threads rather than the global Rayon pool so worker
        // threads blocking on BatchedNNEvaluator never starve candle-core's
        // internal Rayon pool on CPU backends.
        let all_scores: Vec<Vec<(Dir, i32)>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(self.num_trees);
            for _ in 0..self.num_trees {
                let cfg = self.config.clone();
                let board = self.starting_board.clone();
                let snake = self.starting_snake.clone();
                let eval = evaluator.clone();
                handles.push(s.spawn(move || {
                    let mut tree =
                        Tree::new_with_evaulator(cfg, board, snake, eval);
                    tree.get_best_move_with_start_time(start_time);
                    tree.get_root_scores()
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("Multitree worker panicked"))
                .collect()
        });

        let mut dir_map = HashMap::<Dir, i32>::new();
        for root_results in all_scores {
            for dir in &root_results {
                dir_map.insert(
                    dir.0,
                    dir_map.get(&dir.0).unwrap_or(&0).add(dir.1),
                );
            }
        }
        dir_map
            .into_iter()
            .max_by(|x, y| x.1.cmp(&y.1))
            .unwrap_or(((1, 0), 0))
            .0
    }
}

#[cfg(test)]
mod test {

    use super::*;
    use crate::{
        test_utils::scenarios::{
            get_board, get_scenario, AVOID_DEATH_ADVANCED,
            AVOID_HEAD_TO_HEAD_DEATH, MULTI_SNAKE,
        },
        utils::dir_to_string,
    };

    #[test]
    fn test_avoid_wall() {
        let game_state = get_board();
        let mut tree = Multitree::new(
            MonteCarloConfig::default(),
            game_state.board,
            game_state.you,
        );
        let best_move = dir_to_string(tree.get_best_move());
        assert_ne!("up", best_move)
    }

    #[test]
    fn test_avoid_death_advanced() {
        let game_state = get_scenario(AVOID_DEATH_ADVANCED);
        let mut tree = Multitree::new(
            MonteCarloConfig::default(),
            game_state.board,
            game_state.you,
        );
        let best_move = dir_to_string(tree.get_best_move());
        assert_ne!(best_move, "right")
    }

    #[test]
    fn test_avoid_head_to_head_death() {
        let game_state = get_scenario(AVOID_HEAD_TO_HEAD_DEATH);
        let mut tree = Multitree::new(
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
        let mut tree = Multitree::new(
            MonteCarloConfig::default(),
            game_state.board,
            game_state.you,
        );
        assert_eq!(dir_to_string(tree.get_best_move()).is_empty(), false);
    }

    #[test]
    fn test_multitree_batched_nn_no_deadlock() {
        use crate::montecarlo::nn_evaluator::BatchedNNEvaluator;
        use std::time::Duration;

        let game_state = get_scenario(AVOID_DEATH_ADVANCED);
        let evaluator: Arc<dyn Evaluator> = Arc::new(
            BatchedNNEvaluator::new(64, Duration::from_micros(200)).unwrap(),
        );
        let cfg = MonteCarloConfig {
            iterations: 200,
            max_duration: 150,
            evaulator: EvaluatorKind::NEURAL,
            temperature: 0.0,
            exploration_noise: 0.0,
        };
        let mut tree = Multitree {
            num_trees: 10,
            config: cfg,
            starting_board: game_state.board,
            starting_snake: game_state.you,
            evaluator: Some(evaluator),
        };
        let best_move = dir_to_string(tree.get_best_move());
        assert!(!best_move.is_empty());
    }
}
