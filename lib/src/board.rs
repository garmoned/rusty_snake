use rand::seq::SliceRandom;

use crate::{
    models::{Battlesnake, Board, Coord},
    utils,
};
use std::{convert::TryInto, vec};

#[derive(Clone)]
pub struct Action {
    pub snake_id: String,
    pub dir: (i32, i32),
}

const GENERIC_ELIMINATION: &str = "DED";
const SELF_ELIMINATE: &str = "eliminated itself";
const SNAKE_MAX_HEALTH: u32 = 100;

#[derive(Eq, PartialEq, Debug, Clone)]
pub enum EndState {
    Winner(String),
    Playing,
    Tie,
}

impl EndState {
    pub fn is_terminal(&self) -> bool {
        match &self {
            EndState::Winner(_) => true,
            EndState::Playing => false,
            EndState::Tie => true,
        }
    }
}

impl Board {
    pub fn execute_random_move(&mut self, snake_id: &str) -> bool {
        let valid_moves = self.get_valid_moves(snake_id);
        match valid_moves.choose(&mut rand::thread_rng()) {
            Some(&dir) => {
                self.execute_dir(snake_id, dir);
                true
            }
            None => {
                // Even when boxed in, execute a forced fatal move so end-of-turn
                // resolution still runs for the remaining snakes.
                if !self.get_snake(snake_id).is_eliminated() {
                    self.execute_dir(snake_id, utils::UP);
                }
                false
            }
        }
    }

    // Add food randomly.
    pub fn add_food(&mut self) {
        // Find all empty spaces on the board (no live snake body and no existing food).
        let mut empty_spaces = vec![];
        for x in 0..self.width {
            for y in 0..self.height {
                let coord = Coord {
                    x: x as i32,
                    y: y as i32,
                };
                let occupied_by_snake = self
                    .snakes
                    .iter()
                    .any(|s| !s.is_eliminated() && s.body.contains(&coord));
                if !self.food.contains(&coord) && !occupied_by_snake {
                    empty_spaces.push(coord);
                }
            }
        }
        // Choose a random empty space and add food to it.
        if empty_spaces.is_empty() {
            return;
        }
        let random_space =
            empty_spaces.choose(&mut rand::thread_rng()).unwrap();
        self.food.push(random_space.clone());
    }

    pub fn has_valid_moves(&self, snake_id: &str) -> bool {
        let snake = self.get_snake(snake_id);

        if snake.is_eliminated() {
            return false;
        }

        let head = &snake.head;
        let width = self.width();
        let height = self.height();
        for dir in utils::DIRECTIONS {
            let coord = Coord {
                x: head.x + dir.1,
                y: head.y + dir.0,
            };
            if coord.in_bounds(width, height)
                && !self.intersect_any_snake_body(
                    &coord,
                    snake_id,
                    snake.body.len(),
                )
            {
                return true;
            }
        }
        false
    }

    pub fn get_valid_moves(&self, snake_id: &str) -> Vec<(i32, i32)> {
        let mut dirs = Vec::with_capacity(4);
        let snake = self.get_snake(snake_id);

        // A dead snake will stay where it is.
        if snake.is_eliminated() {
            return dirs;
        }

        let head = &snake.head;
        let width = self.width();
        let height = self.height();
        for dir in utils::DIRECTIONS {
            let coord = Coord {
                x: head.x + dir.1,
                y: head.y + dir.0,
            };
            if !coord.in_bounds(width, height) {
                continue;
            }
            if self.intersect_any_snake_body(&coord, snake_id, snake.body.len())
            {
                continue;
            }
            dirs.push(dir)
        }
        dirs
    }

    /// Valid moves for simultaneous-move Battlesnake from a start-of-turn board.
    /// Unlike sequential minimax, every alive snake's current head (`body[0]` for
    /// `len >= 2`) becomes its neck on the next turn, so moving onto any rival's
    /// current head is guaranteed fatal and excluded.
    pub fn get_valid_moves_simultaneous(
        &self,
        snake_id: &str,
    ) -> Vec<(i32, i32)> {
        let mut dirs = Vec::with_capacity(4);
        let snake = self.get_snake(snake_id);
        if snake.is_eliminated() {
            return dirs;
        }

        let head = &snake.head;
        let width = self.width();
        let height = self.height();
        for dir in utils::DIRECTIONS {
            let coord = Coord {
                x: head.x + dir.1,
                y: head.y + dir.0,
            };
            if !coord.in_bounds(width, height) {
                continue;
            }
            let blocked = self.snakes.iter().any(|other| {
                if other.is_eliminated() {
                    return false;
                }
                let blen = other.body.len();
                let tail_is_stacked = blen >= 2
                    && other.body[blen - 1].intersect(&other.body[blen - 2]);
                other.body.iter().enumerate().any(|(idx, seg)| {
                    if idx + 1 == blen && !tail_is_stacked {
                        return false;
                    }
                    seg.intersect(&coord)
                })
            });
            if !blocked {
                dirs.push(dir);
            }
        }
        dirs
    }

    pub fn intersect_any_snake_body(
        &self,
        coord: &Coord,
        snake_id: &str,
        len: usize,
    ) -> bool {
        for other_snake in &self.snakes {
            if other_snake.is_eliminated() {
                continue;
            }
            let body_len = other_snake.body.len();
            let tail_is_stacked = body_len >= 2
                && other_snake.body[body_len - 1]
                    .intersect(&other_snake.body[body_len - 2]);
            for (index, bod) in other_snake.body.iter().enumerate() {
                // Moving into any snake's tail is valid unless the tail is stacked
                // (just ate or spawned); non-stacked tails always vacate on this turn.
                if index == body_len - 1 && !tail_is_stacked {
                    continue;
                }
                // It is valid to move into snakes with lower or equal length than you.
                if index == 0
                    && other_snake.id != snake_id
                    && body_len <= len
                {
                    continue;
                }
                // Moving into anything else is invalid.
                if bod.intersect(coord) {
                    return true;
                }
            }
        }
        false
    }

    pub fn to_string(&self) -> String {
        self.to_string_with_depth(0)
    }

    pub fn width(&self) -> i32 {
        self.width.try_into().unwrap()
    }

    pub fn height(&self) -> i32 {
        self.height.try_into().unwrap()
    }

    pub fn to_string_with_depth(&self, depth: usize) -> String {
        let mut grid = vec![vec!['.'; self.width as usize]; self.height as usize];
        let mut string = String::new();

        let mut depth_string = String::new();
        for _ in 0..depth {
            depth_string += "---";
        }

        for snake in &self.snakes {
            if snake.is_eliminated() {
                continue;
            }
            let head_char = snake.id.chars().next().unwrap_or('S');
            for bod in &snake.body {
                let icon = if bod.intersect(&snake.head) {
                    head_char
                } else {
                    '#'
                };
                if bod.in_bounds(
                    self.width.try_into().unwrap(),
                    self.height.try_into().unwrap(),
                ) {
                    let row = grid.get_mut(bod.y as usize).unwrap();
                    row[bod.x as usize] = icon;
                }
            }
        }

        for food in &self.food {
            if food.in_bounds(self.width(), self.height()) {
                grid[food.y as usize][food.x as usize] = 'O';
            }
        }

        for row in grid.iter().rev() {
            let mut str_row = String::with_capacity(row.len());
            for &ch in row {
                str_row.push(ch);
            }
            string += depth_string.as_ref();
            string += &str_row;
            string += "\n";
        }
        string
    }
}

// Returns true if game is over
// Board is modified directly.
impl Board {
    pub fn execute_action(
        &mut self,
        action: Action,
        last_snake: bool,
    ) -> EndState {
        self.execute(&action.snake_id, action.dir, last_snake)
    }

    pub fn execute_dir(&mut self, snake_id: &str, dir: (i32, i32)) -> EndState {
        self.execute(snake_id, dir, self.is_last_snake(snake_id))
    }

    pub fn is_last_snake(&self, snake_id: &str) -> bool {
        self.snakes
            .iter()
            .rev()
            .find(|s| !s.is_eliminated())
            .map(|s| s.id == snake_id)
            .unwrap_or_else(|| {
                self.snakes.last().map(|s| s.id == snake_id).unwrap_or(false)
            })
    }

    /// Executes a full simultaneous Battlesnake turn for all provided `(snake_id, dir)` pairs.
    pub fn execute_turn(&mut self, moves: &[(&str, (i32, i32))]) -> EndState {
        let end_state = self.get_endstate();
        if end_state.is_terminal() {
            return end_state;
        }

        for &(snake_id, dir) in moves {
            if !self.get_snake(snake_id).is_eliminated() {
                self.move_snake(snake_id, dir);
            }
        }

        self.resolve_turn_end();
        self.get_endstate()
    }

    pub fn execute(
        &mut self,
        snake_id: &str,
        dir: (i32, i32),
        last_snake: bool,
    ) -> EndState {
        let end_state = self.get_endstate();

        match end_state {
            EndState::Winner(_) => return end_state,
            EndState::Playing => { /*continue */ }
            EndState::Tie => return end_state,
        }

        self.move_snake(snake_id, dir);

        // If it is not the last snake only do the moving and immediate self/wall check.
        if !last_snake {
            self.eliminate_snake(snake_id);
            return EndState::Playing;
        }

        self.resolve_turn_end();
        self.get_endstate()
    }

    fn resolve_turn_end(&mut self) {
        self.reduce_snake_health();

        let height: i32 = self.height.try_into().unwrap();
        let width: i32 = self.width.try_into().unwrap();

        // Evaluate wall, self, body, and head-to-head eliminations simultaneously
        // against the post-move board before marking any snake eliminated.
        let mut eliminations: Vec<(usize, &'static str)> = Vec::new();
        for (idx, snake) in self.snakes.iter().enumerate() {
            if snake.is_eliminated() {
                continue;
            }
            if snake.body.is_empty() {
                panic!("Zero length snake")
            }
            if snake.snake_is_out_of_bounds(height, width) {
                eliminations.push((idx, GENERIC_ELIMINATION));
            } else if snake.self_collision() {
                eliminations.push((idx, SELF_ELIMINATE));
            } else if snake.collides_with(&self.snakes) {
                eliminations.push((idx, GENERIC_ELIMINATION));
            }
        }

        for (idx, cause) in eliminations {
            self.snakes[idx].eliminated_cause = Some(cause.to_string());
        }

        // Surviving snakes eat food before starvation elimination.
        self.feed_snakes();

        // Eliminate any remaining snakes that starved after feeding.
        for snake in &mut self.snakes {
            if !snake.is_eliminated() && snake.out_of_health() {
                snake.eliminate();
            }
        }
    }

    fn feed_snakes(&mut self) {
        let mut new_food: Vec<Coord> = vec![];
        for food in &self.food {
            let mut food_has_been_eaten = false;
            for snake in &mut self.snakes {
                if snake.body.is_empty() {
                    continue;
                }
                if snake.eliminated_cause.is_some() {
                    continue;
                }
                if snake.head.intersect(food) {
                    snake.feed_snake();
                    food_has_been_eaten = true
                }
            }
            if !food_has_been_eaten {
                new_food.push(food.clone());
            }
        }
        self.food = new_food
    }

    fn eliminate_snake(&mut self, snake_id: &str) {
        let height: i32 = self.height.try_into().unwrap();
        let width: i32 = self.width.try_into().unwrap();
        for snake in &mut self.snakes {
            if snake.id != snake_id || snake.is_eliminated() {
                continue;
            }
            if snake.body.is_empty() {
                panic!("Zero length snake")
            }
            if snake.out_of_health() {
                snake.eliminate();
            } else if snake.snake_is_out_of_bounds(height, width) {
                snake.eliminate();
            } else if snake.self_collision() {
                snake.self_eliminate();
            }
        }
    }

    fn reduce_snake_health(&mut self) {
        for snake in &mut self.snakes {
            if !snake.is_eliminated() {
                snake.reduce_health()
            }
        }
    }

    fn move_snake(&mut self, snake_id: &str, dir: (i32, i32)) {
        for snake in &mut self.snakes {
            if snake.body.is_empty() {
                panic!("Trying to move snakes with zero length body")
            }

            // Is this hacky? I don't think so.
            if dir == (0, 0) {
                return;
            }

            if snake_id == snake.id {
                let last_index = snake.body.len() - 1;
                let mut new_head = Coord::default();
                new_head.x = snake.body.first().unwrap().x + dir.1;
                new_head.y = snake.body.first().unwrap().y + dir.0;
                snake.body.rotate_left(last_index);
                snake.body.get_mut(0).unwrap().x = new_head.x;
                snake.body.get_mut(0).unwrap().y = new_head.y;
                snake.head = new_head;
            }
        }
    }

    pub fn is_terminal(&self) -> bool {
        self.get_endstate().is_terminal()
    }

    pub fn get_endstate(&self) -> EndState {
        let mut snakes_remaining = 0;
        let mut alive_snake_id = "".to_string();
        for snake in &self.snakes {
            if !snake.is_eliminated() {
                snakes_remaining += 1;
                alive_snake_id = snake.id.clone();
                if snakes_remaining > 1 {
                    return EndState::Playing;
                }
            }
        }

        if snakes_remaining == 1 {
            return EndState::Winner(alive_snake_id);
        }

        EndState::Tie
    }

    pub fn get_snake(&self, snake_id: &str) -> &Battlesnake {
        for snake in &self.snakes {
            if snake.id == snake_id {
                return snake;
            }
        }
        panic!("Snake not found")
    }
}

impl Battlesnake {
    fn eliminate(&mut self) {
        self.eliminated_cause = Some(GENERIC_ELIMINATION.to_string())
    }

    fn feed_snake(&mut self) {
        self.health = SNAKE_MAX_HEALTH;
        self.body.push(self.body.last().unwrap().clone());
        self.length = self.body.len() as u32;
    }

    fn reduce_health(&mut self) {
        if self.health > 0 {
            self.health -= 1
        }
    }

    fn self_collision(&self) -> bool {
        Battlesnake::head_collide_body(&self.head, &self.body)
    }

    fn self_eliminate(&mut self) {
        self.eliminated_cause = Some(SELF_ELIMINATE.to_string())
    }

    fn collides_with(&self, snakes: &Vec<Battlesnake>) -> bool {
        for other_snake in snakes {
            if other_snake.is_eliminated() {
                continue;
            }

            if self.dies_head_to_head(other_snake) {
                return true;
            }
            if self.body_collision(other_snake) {
                return true;
            }
        }
        false
    }

    fn body_collision(&self, other_snake: &Battlesnake) -> bool {
        Battlesnake::head_collide_body(&self.head, &other_snake.body)
    }

    fn dies_head_to_head(&self, other_snake: &Battlesnake) -> bool {
        self.id != other_snake.id
            && self.head.intersect(&other_snake.head)
            && other_snake.body.len() >= self.body.len()
    }

    fn head_collide_body(head: &Coord, body: &Vec<Coord>) -> bool {
        for (i, bod) in body.iter().enumerate() {
            if i == 0 {
                continue;
            }
            if head.intersect(bod) {
                return true;
            }
        }
        false
    }

    fn snake_is_out_of_bounds(&self, height: i32, width: i32) -> bool {
        let head = self.body.first().unwrap();
        head.x >= width || head.x < 0 || head.y >= height || head.y < 0
    }

    fn out_of_health(&self) -> bool {
        self.health == 0
    }

    pub fn is_eliminated(&self) -> bool {
        self.eliminated_cause.is_some()
    }
}

#[cfg(test)]
mod test {
    use crate::{
        board::EndState,
        models::Coord,
        test_utils::scenarios::{
            game_over_board, get_board, get_scenario, AVOID_DEATH_GET_FOOD,
            GET_THE_FOOD,
        },
        utils,
    };

    #[test]
    fn test_game_over() {
        let game_state = game_over_board().board;
        assert_eq!(
            game_state.get_endstate(),
            EndState::Winner("gs_cGHvRfpVm3cx7Y3kqr4dqMfY".to_string())
        )
    }

    #[test]
    fn basic_move() {
        let mut board = get_board().board;
        board.move_snake("short_snake", (1, 0));
    }

    #[test]
    fn dies_to_neck() {
        let mut board = get_board().board;
        board.execute("long_snake", (-1, 0), false);
        assert!(board.is_terminal());
    }

    #[test]
    fn dies_to_out_of_bounds() {
        let mut board = get_board().board;
        board.execute("long_snake", (1, 0), false);
        let winner = board.get_endstate();
        assert_eq!(winner, EndState::Winner("short_snake".to_string()));
    }

    #[test]
    fn survives_move() {
        let mut board = get_board().board;
        board.execute("long_snake", (0, -1), false);
        assert_ne!(board.is_terminal(), true);
    }

    #[test]
    fn test_dies_head_to_head() {
        let mut game = get_scenario(AVOID_DEATH_GET_FOOD);
        let id1 = game.board.snakes[0].id.clone();
        let id2 = game.board.snakes[1].id.clone();
        game.board.execute(&id1, (0, 1), false);
        game.board.execute(&id2, (0, -1), true);
        assert!(game.board.is_terminal());
    }

    #[test]
    fn test_equal_length_head_to_head_ties() {
        let mut board = get_board().board;
        // Position both equal-length (3) snakes facing a shared tile (5, 5).
        board.snakes[0].body = vec![
            Coord { x: 4, y: 5 },
            Coord { x: 3, y: 5 },
            Coord { x: 2, y: 5 },
        ];
        board.snakes[0].head = Coord { x: 4, y: 5 };
        board.snakes[1].body = vec![
            Coord { x: 6, y: 5 },
            Coord { x: 7, y: 5 },
            Coord { x: 8, y: 5 },
        ];
        board.snakes[1].head = Coord { x: 6, y: 5 };

        let id0 = board.snakes[0].id.clone();
        let id1 = board.snakes[1].id.clone();
        board.execute(&id0, utils::RIGHT, false);
        let end = board.execute(&id1, utils::LEFT, true);
        assert_eq!(end, EndState::Tie);
        assert!(board.snakes[0].is_eliminated());
        assert!(board.snakes[1].is_eliminated());
    }

    #[test]
    fn test_eliminated_snake_does_not_block_moves() {
        let mut board = get_board().board;
        board.snakes[1].eliminated_cause = Some("DED".to_string());
        let occupied = board.snakes[1].body[1].clone();
        assert!(!board.intersect_any_snake_body(&occupied, "long_snake", 3));
    }

    #[test]
    fn test_add_food_does_not_duplicate() {
        let mut board = get_board().board;
        board.width = 2;
        board.height = 2;
        board.snakes.clear();
        board.food = vec![
            Coord { x: 0, y: 0 },
            Coord { x: 0, y: 1 },
            Coord { x: 1, y: 0 },
        ];
        board.add_food();
        assert_eq!(board.food.len(), 4);
        assert!(board.food.contains(&Coord { x: 1, y: 1 }));
        // Board is now full of food; adding again must not duplicate.
        board.add_food();
        assert_eq!(board.food.len(), 4);
    }

    #[test]
    fn board_deep_clones() {
        let mut board = get_board().board;
        let board_2 = board.clone();
        board.execute("long_snake", (-1, 0), false);
        assert!(board.is_terminal());
        assert_ne!(board_2.is_terminal(), true);
    }

    #[test]
    fn test_get_easy_food() {
        let mut game = get_scenario(GET_THE_FOOD);
        let id1 = game.board.snakes[0].id.clone();
        let id2 = game.board.snakes[1].id.clone();
        assert_eq!(game.board.snakes.get(0).unwrap().body.len(), 4);
        game.board.execute(&id1, (-1, 0), false);
        game.board.execute(&id2, (0, -1), true);
        assert_eq!(game.board.snakes.get(0).unwrap().body.len(), 5);
        assert_eq!(game.board.snakes.get(0).unwrap().length, 5);
    }

    #[test]
    fn test_execute_turn_simultaneous_wall_and_body_collision_ties() {
        let mut board = get_board().board;
        // Snake 0 is at the top wall (x=5, y=10) and moves UP (out of bounds).
        // Snake 1 moves RIGHT into Snake 0's body at (5, 10) on the same turn.
        board.snakes[0].body = vec![
            Coord { x: 5, y: 10 },
            Coord { x: 5, y: 9 },
            Coord { x: 5, y: 8 },
        ];
        board.snakes[0].head = Coord { x: 5, y: 10 };
        board.snakes[1].body = vec![
            Coord { x: 4, y: 10 },
            Coord { x: 3, y: 10 },
            Coord { x: 2, y: 10 },
        ];
        board.snakes[1].head = Coord { x: 4, y: 10 };

        let id0 = board.snakes[0].id.clone();
        let id1 = board.snakes[1].id.clone();
        let end = board.execute_turn(&[(&id0, utils::UP), (&id1, utils::RIGHT)]);
        assert_eq!(end, EndState::Tie);
        assert!(board.snakes[0].is_eliminated());
        assert!(board.snakes[1].is_eliminated());
    }
}
