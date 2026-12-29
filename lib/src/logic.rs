use std::sync::Arc;

use log::{debug, info};
use serde_json::{json, Value};

use crate::config::{Config, Engine};
use crate::fast_board::FastBoard;
use crate::models::{Battlesnake, Board, Game};
use crate::montecarlo::cache::GameTreeCache;
use crate::montecarlo::evaulator::Evaluator;
use crate::montecarlo::multitree::Multitree;
use crate::montecarlo::tree::Tree;
use crate::utils::dir_to_string;
use crate::{minimax, montecarlo};

pub fn info() -> Value {
    info!("INFO");
    json!({
        "apiversion": "1",
        "author": "count_zero",
        "color": "#07dbca",
        "head": "dragon",
        "tail": "mlh-gene",
    })
}

// start is called when your Battlesnake begins a game
pub fn start(_game: &Game, _turn: &u32, _board: &Board, _you: &Battlesnake) {
    info!("GAME START");
}

// end is called when your Battlesnake finishes a game
pub fn end(_game: &Game, _turn: &u32, _board: &Board, _you: &Battlesnake) {
    info!("GAME OVER");
}

pub fn get_move(board: &Board, you: &Battlesnake) -> Value {
    let config = Config::load();
    get_move_with_state(board, you, &config, None)
}

pub fn get_move_with_state(
    board: &Board,
    you: &Battlesnake,
    config: &Config,
    evaluator: Option<Arc<dyn Evaluator>>,
) -> Value {
    get_move_for_game(None, board, you, config, evaluator, None)
}

pub fn get_move_for_game(
    game: Option<&Game>,
    board: &Board,
    you: &Battlesnake,
    config: &Config,
    evaluator: Option<Arc<dyn Evaluator>>,
    tree_cache: Option<&GameTreeCache>,
) -> Value {
    match &config.engine {
        Engine::MonteCarlo(mc_config) => {
            let mut effective_cfg = mc_config.clone();
            if let Some(g) = game {
                if g.timeout > 0 && effective_cfg.max_duration > 0 {
                    let safe_cap = (g.timeout as u64).saturating_sub(100).max(50);
                    effective_cfg.max_duration =
                        effective_cfg.max_duration.min(safe_cap);
                }
            }

            // Use persistent per-game subtree caching for single-tree MCTS (default for NN)
            // on boards that fit FastBoard.
            let num_trees = Multitree::default_num_trees(&effective_cfg);
            if num_trees <= 1
                && FastBoard::try_from_board(board).is_some()
            {
                if let (Some(g), Some(cache)) = (game, tree_cache) {
                    let mut tree = match cache.take(&g.id) {
                        Some(mut existing) => {
                            let reused = existing.advance_to_board(board);
                            existing.set_max_duration(effective_cfg.max_duration);
                            debug!(
                                "game={} subtree_reuse={} carried_sims={} cache_hits={}",
                                g.id,
                                reused,
                                existing.root_sims(),
                                existing.cache_hits()
                            );
                            existing
                        }
                        None => match evaluator {
                            Some(eval) => Tree::new_with_evaulator(
                                effective_cfg,
                                board.clone(),
                                you.clone(),
                                eval,
                            ),
                            None => Tree::new(
                                effective_cfg,
                                board.clone(),
                                you.clone(),
                            ),
                        },
                    };
                    let tup = tree.get_best_move();
                    cache.put(g.id.clone(), tree);
                    return json!({ "move": dir_to_string(tup) });
                }
            }

            let mut tree = match evaluator {
                Some(eval) => montecarlo::multitree::Multitree::new_with_evaluator(
                    effective_cfg,
                    board.clone(),
                    you.clone(),
                    eval,
                ),
                None => montecarlo::multitree::Multitree::new(
                    effective_cfg,
                    board.clone(),
                    you.clone(),
                ),
            };
            let tup = tree.get_best_move();
            json!({ "move": dir_to_string(tup) })
        }
        Engine::MiniMax(mm_config) => {
            let tree =
                minimax::Tree::new(mm_config.clone(), board.clone(), you.clone());
            let tup = tree.get_best_move();
            json!({ "move": dir_to_string(tup) })
        }
    }
}
