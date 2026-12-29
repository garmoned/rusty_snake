#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Evaluator {
    RANDOM,
    NEURAL,
}

#[derive(Clone, Debug)]
pub struct MonteCarloConfig {
    pub iterations: i64,
    pub max_duration: u64,
    pub evaulator: Evaluator,
    /// Move sampling temperature (`0.0` = deterministic argmax).
    pub temperature: f64,
    /// Root policy noise mixing weight (`0.0` = disabled, e.g. `0.25` for self-play).
    pub exploration_noise: f64,
}

impl MonteCarloConfig {
    const ITERATIONS: &str = "MONTE_CARLO_ITERATIONS";
    const MAX_DURATION: &str = "MONTE_CARLO_MAX_DURATION";
    const EVALUATOR: &str = "MONTE_CARLO_EVALUATOR";

    pub fn load() -> Self {
        let evaulator = match std::env::var(MonteCarloConfig::EVALUATOR)
            .unwrap_or_else(|_| "random".to_string())
            .to_lowercase()
            .as_str()
        {
            "neural" => Evaluator::NEURAL,
            _ => Evaluator::RANDOM,
        };
        Self {
            iterations: std::env::var(MonteCarloConfig::ITERATIONS)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(6000),
            max_duration: std::env::var(MonteCarloConfig::MAX_DURATION)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(400),
            evaulator,
            temperature: 0.0,
            exploration_noise: 0.0,
        }
    }

    pub fn default() -> Self {
        Self {
            iterations: 6000,
            max_duration: 500, // In milliseconds.
            evaulator: Evaluator::RANDOM,
            temperature: 0.0,
            exploration_noise: 0.0,
        }
    }

    /// Fixed-iteration config for self-play training (avoids 500ms/move wall-clock stalls).
    pub fn training(iterations: i64) -> Self {
        Self {
            iterations,
            max_duration: 0, // No wall-clock cap; run exact iteration budget.
            evaulator: Evaluator::NEURAL,
            temperature: 1.0,
            exploration_noise: 0.25,
        }
    }
}
#[derive(Clone, Debug)]
pub struct MiniMaxConfig {
    pub depth: usize,
}

impl MiniMaxConfig {
    const MINIMAX_DEPTH: &str = "MINIMAX_DEPTH";
    pub fn load() -> Self {
        Self {
            depth: std::env::var(MiniMaxConfig::MINIMAX_DEPTH)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(11),
        }
    }

    #[cfg(test)]
    pub fn default() -> Self {
        Self { depth: 11 }
    }
}

#[derive(Clone, Debug)]
pub enum Engine {
    MonteCarlo(MonteCarloConfig),
    MiniMax(MiniMaxConfig),
}

impl Engine {
    const ENGINE: &str = "ENGINE";
    const MONTECARLO: &str = "monte_carlo";
    const MINIMAX: &str = "mini_max";

    pub fn load() -> Self {
        let engine_type = std::env::var(Engine::ENGINE)
            .unwrap_or_else(|_| Engine::MONTECARLO.to_string());

        if engine_type == Engine::MONTECARLO {
            return Engine::MonteCarlo(MonteCarloConfig::load());
        }
        if engine_type == Engine::MINIMAX {
            return Engine::MiniMax(MiniMaxConfig::load());
        }
        panic!("Invalid engine type configured: {}", engine_type)
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub engine: Engine,
}

impl Config {
    pub fn load() -> Self {
        Config {
            engine: Engine::load(),
        }
    }
}
