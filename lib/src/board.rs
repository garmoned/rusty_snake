use rand::seq::SliceRandom;

use crate::{
    models::{Battlesnake, Board, Coord},
    utils,
};
use std::{collections::HashMap, convert::TryInto, vec};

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
            None => false,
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
                if !self.food.contains(&coord)
                    && !self.intersect_any_snake_body(&coord, "", 0)
                {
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
                // It is valid to move into your own tail unless the tail is stacked (just ate).
                if snake_id == other_snake.id
                    && index == body_len - 1
                    && !tail_is_stacked
                {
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
        let mut grid = vec![];
        for _ in 0..self.height {
            let mut row = vec![];
            for _ in 0..self.width {
                row.push(".")
            }
            grid.push(row)
        }
        let mut string = "".to_string();

        let mut depth_string = "".to_string();
        for _ in 0..depth {
            depth_string += "---";
        }

        for snake in &self.snakes {
            for bod in &snake.body {
                let mut icon = "#";
                if bod.intersect(&snake.head) {
                    icon = snake.id.get(0..1).unwrap();
                }
                if bod.in_bounds(
                    self.width.try_into().unwrap(),
                    self.height.try_into().unwrap(),
                ) {
                    let row = grid.get_mut(bod.y as usize).unwrap();
                    row[bod.x as usize] = icon
                }
            }
        }

        for food in &self.food {
            if food.in_bounds(self.width(), self.height()) {
                grid[food.y as usize][food.x as usize] = "O";
            }
        }

        for row in grid.iter().rev() {
            let mut str_row = "".to_string();
            for ch in row {
                str_row += ch;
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
        self.eliminate_snake(snake_id);

        // If it is not the last snake only do the moving.
        if !last_snake {
            return EndState::Playing;
        }

        self.reduce_snake_health();
        self.eliminate_via_collisions();
        self.feed_snakes();
        self.eliminate_snakes();

        self.get_endstate()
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

    fn eliminate_snakes(&mut self) {
        let height: i32 = self.height.try_into().unwrap();
        let width: i32 = self.width.try_into().unwrap();
        for snake in &mut self.snakes {
            if snake.is_eliminated() {
                continue;
            }
            if snake.body.is_empty() {
                panic!("Zero length snake")
            }

            if snake.out_of_health() {
                snake.eliminate();
                continue;
            }
            if snake.snake_is_out_of_bounds(height, width) {
                snake.eliminate();
                continue;
            }
            if snake.self_collision() {
                snake.self_eliminate();
                continue;
            }
        }
    }

    fn eliminate_via_collisions(&mut self) {
        let mut is_eliminated = HashMap::<String, bool>::new();
        for snake in &self.snakes {
            if snake.is_eliminated() {
                is_eliminated.insert(snake.id.to_string(), false);
                continue;
            }
            is_eliminated.insert(
                snake.id.to_string(),
                snake.collides_with(&self.snakes),
            );
        }

        for snake in &mut self.snakes {
            if *is_eliminated.get(&snake.id).unwrap() {
                snake.eliminate();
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
            if self.has_valid_moves(&snake.id) {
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
}
