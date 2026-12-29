
use std::env;

use snake_lib::{
    learning::simulation::{RunMode, Trainer, TrainerConfig},
    test_utils::scenarios::get_board,
};

fn main() {
    if env::var("RUST_LOG").is_err() {
        env::set_var("RUST_LOG", "info");
    }
    env_logger::init();

    let args = env::args().collect::<Vec<String>>();
    if args.len() != 4 {
        eprintln!("Usage: {} <batch_size> <batches> <run_mode>", args[0]);
        eprintln!("  run_mode: train | bench_mark");
        std::process::exit(1);
    }

    let batch_size = args[1].parse::<u64>().unwrap_or_else(|e| {
        eprintln!("Invalid batch_size '{}': {}", args[1], e);
        std::process::exit(1);
    });
    let batches = args[2].parse::<u64>().unwrap_or_else(|e| {
        eprintln!("Invalid batches '{}': {}", args[2], e);
        std::process::exit(1);
    });
    let run_mode = args[3].parse::<RunMode>().unwrap_or_else(|e| {
        eprintln!("Invalid run_mode '{}': {}", args[3], e);
        std::process::exit(1);
    });

    let config = TrainerConfig {
        batch_size,
        batches,
        run_mode,
    };

    let mut board = get_board();
    let num_snakes: usize = env::var("TRAIN_NUM_SNAKES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(board.board.snakes.len())
        .clamp(2, 8);
    if num_snakes > board.board.snakes.len() {
        let template = board.board.snakes[0].clone();
        while board.board.snakes.len() < num_snakes {
            let idx = board.board.snakes.len();
            let mut s = template.clone();
            s.id = format!("snake_{}", idx);
            s.name = format!("snake_{}", idx);
            board.board.snakes.push(s);
        }
    } else if num_snakes < board.board.snakes.len() {
        board.board.snakes.truncate(num_snakes);
    }
    println!("Configured trainer board with {} snakes", board.board.snakes.len());

    let mut trainer = Trainer::new(&board.board, config).unwrap_or_else(|e| {
        eprintln!("Failed to initialize trainer: {}", e);
        std::process::exit(1);
    });
    trainer.run();
}
