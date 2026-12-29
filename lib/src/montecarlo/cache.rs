use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::tree::Tree;

struct CachedEntry {
    tree: Tree,
    last_used: Instant,
}

/// Thread-safe per-game MCTS tree cache keyed by `game.id` for cross-turn
/// subtree reuse in the HTTP server.
///
/// Trees are moved *out* on `take` during `/move` search and moved back on `put`
/// so concurrent games never block one another while searching.
pub struct GameTreeCache {
    entries: Mutex<HashMap<String, CachedEntry>>,
    ttl: Duration,
    max_games: usize,
}

impl GameTreeCache {
    pub fn new(ttl: Duration, max_games: usize) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            ttl,
            max_games: max_games.max(1),
        }
    }

    pub fn default_server_cache() -> Self {
        Self::new(Duration::from_secs(300), 64)
    }

    pub fn take(&self, game_id: &str) -> Option<Tree> {
        let mut map = self.entries.lock().unwrap();
        let now = Instant::now();
        map.retain(|_, v| now.duration_since(v.last_used) < self.ttl);
        map.remove(game_id).map(|e| e.tree)
    }

    pub fn put(&self, game_id: String, tree: Tree) {
        let mut map = self.entries.lock().unwrap();
        let now = Instant::now();
        map.retain(|_, v| now.duration_since(v.last_used) < self.ttl);
        while map.len() >= self.max_games {
            if let Some(oldest_key) = map
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
            {
                map.remove(&oldest_key);
            } else {
                break;
            }
        }
        map.insert(
            game_id,
            CachedEntry {
                tree,
                last_used: now,
            },
        );
    }

    pub fn remove(&self, game_id: &str) {
        let mut map = self.entries.lock().unwrap();
        map.remove(game_id);
    }

    pub fn len(&self) -> usize {
        self.entries.lock().unwrap().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Evaluator as EvaluatorKind, MonteCarloConfig};
    use crate::montecarlo::evaulator::Evaluator;
    use crate::montecarlo::nn_evaluator::NNEvaulator;
    use crate::test_utils::scenarios::get_board;
    use std::sync::Arc;

    #[test]
    fn cache_reuses_and_evicts_games() {
        let cache = GameTreeCache::new(Duration::from_secs(60), 2);
        let gs = get_board();
        let eval: Arc<dyn Evaluator> = Arc::new(NNEvaulator::new().unwrap());
        let cfg = MonteCarloConfig {
            iterations: 10,
            max_duration: 0,
            evaulator: EvaluatorKind::NEURAL,
            temperature: 0.0,
            exploration_noise: 0.0,
        };

        let mut t1 = Tree::new_with_evaulator(
            cfg.clone(),
            gs.board.clone(),
            gs.you.clone(),
            eval.clone(),
        );
        t1.get_best_move();
        cache.put("game-1".to_string(), t1);
        assert_eq!(cache.len(), 1);

        let taken = cache.take("game-1");
        assert!(taken.is_some());
        assert_eq!(cache.len(), 0);

        cache.put("game-1".to_string(), taken.unwrap());
        cache.remove("game-1");
        assert_eq!(cache.len(), 0);
    }
}
