use std::sync::Arc;

use log::info;
use serde_json::{json, Value};

use crate::config::{Config, Engine};
use crate::models::{Battlesnake, Board, Game};
use crate::montecarlo::evaulator::Evaluator;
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
    match &config.engine {
        Engine::MonteCarlo(mc_config) => {
            let mut tree = match evaluator {
                Some(eval) => montecarlo::multitree::Multitree::new_with_evaluator(
                    mc_config.clone(),
                    board.clone(),
                    you.clone(),
                    eval,
                ),
                None => montecarlo::multitree::Multitree::new(
                    mc_config.clone(),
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
