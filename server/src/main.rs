#[macro_use]
extern crate rocket;
use rocket::fairing::AdHoc;
use rocket::http::Status;
use rocket::info;
use rocket::serde::json::Json;
use rocket::State;
use serde_json::Value;
use snake_lib::config::{Config, Engine, Evaluator as EvaluatorKind};
use snake_lib::logic;
use snake_lib::models::GameState;
use snake_lib::montecarlo::cache::GameTreeCache;
use snake_lib::montecarlo::evaulator::Evaluator;
use snake_lib::montecarlo::nn_evaluator::BatchedNNEvaluator;
use std::env;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

struct ServerState {
    config: Config,
    evaluator: Option<Arc<dyn Evaluator>>,
    tree_cache: GameTreeCache,
}

#[get("/")]
fn handle_index() -> Json<Value> {
    Json(logic::info())
}

#[post("/start", format = "json", data = "<start_req>")]
fn handle_start(start_req: Json<GameState>) -> Status {
    logic::start(
        &start_req.game,
        &start_req.turn,
        &start_req.board,
        &start_req.you,
    );

    Status::Ok
}

#[post("/move", format = "json", data = "<move_req>")]
fn handle_move(
    move_req: Json<GameState>,
    state: &State<ServerState>,
) -> Json<Value> {
    let response = logic::get_move_for_game(
        Some(&move_req.game),
        &move_req.board,
        &move_req.you,
        &state.config,
        state.evaluator.clone(),
        Some(&state.tree_cache),
    );
    Json(response)
}

#[post("/end", format = "json", data = "<end_req>")]
fn handle_end(
    end_req: Json<GameState>,
    state: &State<ServerState>,
) -> Status {
    state.tree_cache.remove(&end_req.game.id);
    logic::end(&end_req.game, &end_req.turn, &end_req.board, &end_req.you);

    Status::Ok
}

#[launch]
fn rocket() -> _ {
    dotenvy::dotenv().ok();
    if let Ok(port) = env::var("PORT") {
        env::set_var("ROCKET_PORT", &port);
    }

    if env::var("RUST_LOG").is_err() {
        env::set_var("RUST_LOG", "info");
    }

    env_logger::init();

    let config = Config::load();
    let evaluator: Option<Arc<dyn Evaluator>> = match &config.engine {
        Engine::MonteCarlo(mc) if mc.evaulator == EvaluatorKind::NEURAL => {
            let num_trees: usize = env::var("NUM_TREES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1)
                .max(1);
            let (max_batch, max_wait) = if num_trees <= 1 {
                (16, Duration::ZERO)
            } else {
                ((num_trees * 16).clamp(16, 128), Duration::from_micros(200))
            };
            let nn = BatchedNNEvaluator::new(max_batch, max_wait)
                .expect("Failed to initialize NN");
            info!(
                "Initialized batched NN evaluator on {:?} (num_trees={}, max_batch={})",
                nn.device(),
                num_trees,
                max_batch
            );
            let weight_path = env::var("MODEL_PATH")
                .unwrap_or_else(|_| "./data/models/basic.safetensor".to_string());
            if Path::new(&weight_path).exists() {
                info!("Loading neural weights from {}", weight_path);
                nn.load_weights(&weight_path)
                    .expect("Failed to load neural weights");
            } else {
                log::warn!(
                    "Neural weights not found at {}; running with randomly initialized weights",
                    weight_path
                );
            }
            Some(Arc::new(nn))
        }
        _ => None,
    };

    info!("Starting Battlesnake Server...");

    rocket::build()
        .manage(ServerState {
            config,
            evaluator,
            tree_cache: GameTreeCache::default_server_cache(),
        })
        .attach(AdHoc::on_response("Server ID Middleware", |_, res| {
            Box::pin(async move {
                res.set_raw_header("Server", "Rusty_Snake");
            })
        }))
        .mount(
            "/",
            routes![handle_index, handle_start, handle_move, handle_end],
        )
}
