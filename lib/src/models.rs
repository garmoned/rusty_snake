use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::HashMap, convert::TryInto, ops::Add};

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Game {
    pub id: String,
    pub ruleset: HashMap<String, Value>,
    pub timeout: u32,
}

#[derive(Deserialize, Serialize, Debug, Clone, Hash)]
pub struct Board {
    pub height: u32,
    pub width: u32,
    pub food: Vec<Coord>,
    pub snakes: Vec<Battlesnake>,
    pub hazards: Vec<Coord>,
    pub winner: Option<String>,
}

impl PartialEq for Board {
    fn eq(&self, other: &Self) -> bool {
        self.height == other.height
            && self.width == other.width
            && self.food == other.food
            && self.snakes == other.snakes
            && self.hazards == other.hazards
            && self.winner == other.winner
    }
}

#[derive(Deserialize, Serialize, Debug, Clone, Hash)]
pub struct Battlesnake {
    pub id: String,
    pub name: String,
    pub health: u32,
    pub body: Vec<Coord>,
    pub head: Coord,
    pub length: u32,
    pub latency: String,
    pub shout: Option<String>,
    pub eliminated_cause: Option<String>,
}

impl PartialEq for Battlesnake {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.name == other.name
            && self.health == other.health
            && self.body == other.body
            && self.head == other.head
            && self.length == other.length
            && self.latency == other.latency
            && self.shout == other.shout
            && self.eliminated_cause == other.eliminated_cause
    }
}

#[derive(Deserialize, Serialize, Debug, Clone, Hash, Eq, PartialEq)]
pub struct Coord {
    pub x: i32,
    pub y: i32,
}

impl Coord {
    pub fn x_shifted(&self, shift: usize) -> usize {
        (self.x.add(shift as i32)).try_into().unwrap()
    }

    pub fn y_shifted(&self, shift: usize) -> usize {
        (self.y.add(shift as i32)).try_into().unwrap()
    }

    pub fn x(&self) -> usize {
        self.x.try_into().unwrap()
    }
    pub fn y(&self) -> usize {
        self.y.try_into().unwrap()
    }

    pub fn default() -> Self {
        Self { x: 0, y: 0 }
    }

    pub fn intersect(&self, coord: &Coord) -> bool {
        self.x == coord.x && self.y == coord.y
    }

    pub fn in_bounds(&self, width: i32, height: i32) -> bool {
        self.x < width && self.y < height && self.y >= 0 && self.x >= 0
    }
}

#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct GameState {
    pub game: Game,
    pub turn: u32,
    pub board: Board,
    pub you: Battlesnake,
}

impl PartialEq for GameState {
    fn eq(&self, other: &Self) -> bool {
        self.turn == other.turn && self.board == other.board
    }
}
