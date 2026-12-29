use crate::{
    fast_board::FastBoard,
    models::{Board, Coord},
    utils,
};
use std::collections::VecDeque;

// Uses zero-allocation u128 bitboard dilation for standard boards (<=128 cells),
// falling back to VecDeque BFS for oversized non-standard boards.
pub fn floodfill(board: &Board, snake_id: &str) -> usize {
    if let Some(fast) = FastBoard::try_from_board(board) {
        if let Some(idx) = board.snakes.iter().position(|s| s.id == snake_id) {
            return fast.static_floodfill(idx);
        }
        return 0;
    }

    let width = board.width as usize;
    let height = board.height as usize;
    let width_i32 = board.width();
    let height_i32 = board.height();
    let total_cells = width * height;

    let mut barriers = vec![false; total_cells];
    let mut filled_tiles = vec![false; total_cells];

    let mut target_snake = None;
    for snake in &board.snakes {
        if snake.id == snake_id {
            target_snake = Some(snake);
        }
        if snake.is_eliminated() {
            continue;
        }
        for coord in &snake.body {
            if coord.in_bounds(width_i32, height_i32) {
                barriers[coord.y() * width + coord.x()] = true;
            }
        }
    }

    let target_snake = match target_snake {
        Some(s) if !s.is_eliminated() && !s.body.is_empty() => s,
        _ => return 0,
    };

    let start_head = &target_snake.body[0];
    if !start_head.in_bounds(width_i32, height_i32) {
        return 0;
    }

    let mut filled_count = 0;
    let mut q = VecDeque::<Coord>::with_capacity(total_cells);
    q.push_back(start_head.clone());

    while let Some(expand_from) = q.pop_front() {
        for (dy, dx) in utils::DIRECTIONS {
            let new_explore = Coord {
                x: expand_from.x + dx,
                y: expand_from.y + dy,
            };
            if !new_explore.in_bounds(width_i32, height_i32) {
                continue;
            }
            let idx = new_explore.y() * width + new_explore.x();
            // If the space is empty, in bounds, and unexplored mark it as accessible
            // and push it to be explored further from
            if !barriers[idx] && !filled_tiles[idx] {
                filled_tiles[idx] = true;
                filled_count += 1;
                q.push_back(new_explore);
            }
        }
    }

    // Body in the fill to avoid getting punished for getting bigger.
    filled_count + target_snake.body.len()
}

#[cfg(test)]
mod test {

    use super::floodfill;
    use crate::test_utils::scenarios::get_board;

    #[test]
    fn test_flood_fill() {
        let game_state = get_board().board;
        assert_eq!(floodfill(&game_state, "long_snake"), 118);
        assert_eq!(floodfill(&game_state, "short_snake"), 118);
    }

    #[test]
    fn test_flood_fill_non_square_board() {
        let mut board = get_board().board;
        board.width = 15;
        board.height = 11;
        // Ensure non-square board does not panic and computes reachable tiles accurately.
        let fill = floodfill(&board, "long_snake");
        assert_eq!(fill, 15 * 11 - 3);
    }
}
