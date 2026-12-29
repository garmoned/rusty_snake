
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

    let board = get_board();
    let mut trainer = Trainer::new(&board.board, config).unwrap_or_else(|e| {
        eprintln!("Failed to initialize trainer: {}", e);
        std::process::exit(1);
    });
    trainer.run();
}
