use crate::{
    board::EndState,
    models::{Board, Coord},
    utils,
};

pub const MAX_CELLS: usize = 128;
pub const MAX_SNAKES: usize = 8;
const RING_MASK: usize = MAX_CELLS - 1;
const OOB_CELL: u8 = 255;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FastEndState {
    Playing,
    Winner(u8),
    Tie,
}

impl FastEndState {
    #[inline]
    pub fn is_terminal(self) -> bool {
        !matches!(self, FastEndState::Playing)
    }

    pub fn to_end_state(self, snake_ids: &[String]) -> EndState {
        match self {
            FastEndState::Playing => EndState::Playing,
            FastEndState::Tie => EndState::Tie,
            FastEndState::Winner(idx) => EndState::Winner(
                snake_ids
                    .get(idx as usize)
                    .cloned()
                    .unwrap_or_default(),
            ),
        }
    }
}

/// Compile-time SplitMix64 helper for deterministic Zobrist hash tables.
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

struct ZobristTables {
    food: [u64; MAX_CELLS],
    snake_body: [[u64; MAX_CELLS]; MAX_SNAKES],
    seg_order: [u64; MAX_CELLS],
    snake_health: [[u64; 101]; MAX_SNAKES],
    snake_len: [[u64; MAX_CELLS + 1]; MAX_SNAKES],
    snake_alive: [u64; MAX_SNAKES],
}

const fn build_zobrist_tables() -> ZobristTables {
    let mut seed: u64 = 0x51A4_E001_CAFE_BABE;
    let mut food = [0u64; MAX_CELLS];
    let mut snake_body = [[0u64; MAX_CELLS]; MAX_SNAKES];
    let mut seg_order = [0u64; MAX_CELLS];
    let mut snake_health = [[0u64; 101]; MAX_SNAKES];
    let mut snake_len = [[0u64; MAX_CELLS + 1]; MAX_SNAKES];
    let mut snake_alive = [0u64; MAX_SNAKES];

    let mut i = 0;
    while i < MAX_CELLS {
        seed = splitmix64(seed);
        food[i] = seed;
        seed = splitmix64(seed);
        seg_order[i] = seed;
        i += 1;
    }

    let mut s = 0;
    while s < MAX_SNAKES {
        seed = splitmix64(seed);
        snake_alive[s] = seed;

        let mut c = 0;
        while c < MAX_CELLS {
            seed = splitmix64(seed);
            snake_body[s][c] = seed;
            c += 1;
        }
        let mut h = 0;
        while h <= 100 {
            seed = splitmix64(seed);
            snake_health[s][h] = seed;
            h += 1;
        }
        let mut l = 0;
        while l <= MAX_CELLS {
            seed = splitmix64(seed);
            snake_len[s][l] = seed;
            l += 1;
        }
        s += 1;
    }

    ZobristTables {
        food,
        snake_body,
        seg_order,
        snake_health,
        snake_len,
        snake_alive,
    }
}

static ZOBRIST: ZobristTables = build_zobrist_tables();

#[derive(Copy, Clone, Debug)]
pub struct FastSnake {
    body: [u8; MAX_CELLS],
    pub body_mask: u128,
    head_idx: u8,
    pub len: u8,
    pub health: u8,
    pub alive: bool,
}

impl FastSnake {
    pub const fn empty() -> Self {
        Self {
            body: [0; MAX_CELLS],
            body_mask: 0,
            head_idx: 0,
            len: 0,
            health: 0,
            alive: false,
        }
    }

    #[inline(always)]
    pub fn head(&self) -> u8 {
        self.body[self.head_idx as usize]
    }

    #[inline(always)]
    pub fn segment(&self, i: usize) -> u8 {
        self.body[(self.head_idx as usize + i) & RING_MASK]
    }

    #[inline(always)]
    pub fn tail(&self) -> u8 {
        self.segment((self.len as usize).saturating_sub(1))
    }

    #[inline(always)]
    pub fn tail_is_stacked(&self) -> bool {
        let l = self.len as usize;
        l >= 2 && self.segment(l - 1) == self.segment(l - 2)
    }

    /// Bitmask of segments that will remain occupied after this snake steps
    /// (excludes an unstacked tail, which always vacates on the turn).
    #[inline(always)]
    pub fn non_tail_mask(&self) -> u128 {
        if !self.alive || self.len == 0 {
            return 0;
        }
        if self.tail_is_stacked() {
            self.body_mask
        } else {
            let tail = self.tail();
            if (tail as usize) < MAX_CELLS {
                self.body_mask & !(1u128 << tail)
            } else {
                self.body_mask
            }
        }
    }

    /// Advances the snake one step in `dir_idx` (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT).
    /// Returns `(moved_out_of_bounds, non_head_mask)` where `non_head_mask` is the
    /// exact bitmask of `new_body[1..len]` for simultaneous collision resolution.
    #[inline]
    fn step_move(&mut self, dir_idx: u8, width: u8, height: u8) -> (bool, u128) {
        let l = self.len as usize;
        if l == 0 {
            return (true, 0);
        }

        let old_head = self.head();

        // Remove the vacating tail bit unless the tail is stacked.
        if l == 1 {
            self.body_mask = 0;
        } else {
            let old_tail = self.segment(l - 1);
            let new_tail = self.segment(l - 2);
            if old_tail != new_tail && (old_tail as usize) < MAX_CELLS {
                self.body_mask &= !(1u128 << old_tail);
            }
        }
        // After dropping the tail, `body_mask` holds exactly segments 0..l-1 of the
        // pre-move body, which are segments 1..l of the post-move body.
        let non_head_mask = self.body_mask;

        let new_head = if (old_head as usize) >= MAX_CELLS {
            None
        } else {
            let x = old_head % width;
            let y = old_head / width;
            match dir_idx as usize {
                utils::UP_IDX => {
                    if y + 1 < height {
                        Some(old_head + width)
                    } else {
                        None
                    }
                }
                utils::DOWN_IDX => {
                    if y > 0 {
                        Some(old_head - width)
                    } else {
                        None
                    }
                }
                utils::LEFT_IDX => {
                    if x > 0 {
                        Some(old_head - 1)
                    } else {
                        None
                    }
                }
                utils::RIGHT_IDX => {
                    if x + 1 < width {
                        Some(old_head + 1)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };

        self.head_idx = ((self.head_idx as usize + MAX_CELLS - 1) & RING_MASK) as u8;
        match new_head {
            Some(nh) => {
                self.body[self.head_idx as usize] = nh;
                self.body_mask |= 1u128 << nh;
                (false, non_head_mask)
            }
            None => {
                self.body[self.head_idx as usize] = OOB_CELL;
                (true, non_head_mask)
            }
        }
    }

    #[inline]
    fn feed(&mut self) {
        self.health = 100;
        let l = self.len as usize;
        if l > 0 && l < MAX_CELLS {
            let tail = self.tail();
            let append_pos = (self.head_idx as usize + l) & RING_MASK;
            self.body[append_pos] = tail;
            self.len += 1;
        }
    }
}

/// Precomputed per-step unlock bitmasks for time-aware (vacate-turn) BFS.
pub struct VacateSchedule {
    pub passable_0: u128,
    pub unlock_at: [u128; MAX_CELLS],
    pub vacate: [u8; MAX_CELLS],
    pub max_vacate: u8,
}

/// Compact, allocation-free, `Copy` bitboard representation of a Battlesnake board
/// (up to 128 cells, e.g. 11x11 = 121, and up to 8 snakes).
#[derive(Copy, Clone, Debug)]
pub struct FastBoard {
    pub width: u8,
    pub height: u8,
    pub board_mask: u128,
    pub not_left_col: u128,
    pub not_right_col: u128,
    pub even_mask: u128,
    pub food_mask: u128,
    pub num_snakes: u8,
    pub snakes: [FastSnake; MAX_SNAKES],
}

impl FastBoard {
    /// Converts a JSON/serde `Board` into a `FastBoard`, preserving the order of
    /// `board.snakes`. Returns `None` if dimensions exceed 128 cells or >8 snakes.
    pub fn try_from_board(board: &Board) -> Option<Self> {
        let w = board.width as usize;
        let h = board.height as usize;
        let total = w.checked_mul(h)?;
        if w == 0 || h == 0 || total > MAX_CELLS || board.snakes.len() > MAX_SNAKES {
            return None;
        }
        let width = w as u8;
        let height = h as u8;
        let (board_mask, not_left_col, not_right_col, even_mask) =
            Self::compute_geometry_masks(width, height);

        let mut food_mask = 0u128;
        for f in &board.food {
            if f.x >= 0 && f.y >= 0 && (f.x as usize) < w && (f.y as usize) < h {
                let idx = (f.y as usize) * w + (f.x as usize);
                food_mask |= 1u128 << idx;
            }
        }

        let mut snakes = [FastSnake::empty(); MAX_SNAKES];
        for (i, s) in board.snakes.iter().enumerate() {
            snakes[i] = Self::convert_snake(s, w, h);
        }

        Some(Self {
            width,
            height,
            board_mask,
            not_left_col,
            not_right_col,
            even_mask,
            food_mask,
            num_snakes: board.snakes.len() as u8,
            snakes,
        })
    }

    /// Converts a `Board` into a `FastBoard` aligned to an existing `snake_ids`
    /// ordering (e.g., across turns in a live game where eliminated snakes may be
    /// removed from `board.snakes` by the Battlesnake engine).
    /// Returns `None` if an unknown alive snake appears or board dimensions don't fit.
    pub fn try_from_board_with_order(
        board: &Board,
        snake_ids: &[String],
    ) -> Option<Self> {
        let w = board.width as usize;
        let h = board.height as usize;
        let total = w.checked_mul(h)?;
        if w == 0 || h == 0 || total > MAX_CELLS || snake_ids.len() > MAX_SNAKES {
            return None;
        }
        // Reject if any alive snake on the board isn't in `snake_ids`.
        for s in &board.snakes {
            if !s.is_eliminated() && !snake_ids.iter().any(|id| id == &s.id) {
                return None;
            }
        }

        let width = w as u8;
        let height = h as u8;
        let (board_mask, not_left_col, not_right_col, even_mask) =
            Self::compute_geometry_masks(width, height);

        let mut food_mask = 0u128;
        for f in &board.food {
            if f.x >= 0 && f.y >= 0 && (f.x as usize) < w && (f.y as usize) < h {
                let idx = (f.y as usize) * w + (f.x as usize);
                food_mask |= 1u128 << idx;
            }
        }

        let mut snakes = [FastSnake::empty(); MAX_SNAKES];
        for (slot, id) in snake_ids.iter().enumerate() {
            if let Some(s) = board.snakes.iter().find(|s| s.id == *id) {
                snakes[slot] = Self::convert_snake(s, w, h);
            } else {
                snakes[slot] = FastSnake::empty();
            }
        }

        Some(Self {
            width,
            height,
            board_mask,
            not_left_col,
            not_right_col,
            even_mask,
            food_mask,
            num_snakes: snake_ids.len() as u8,
            snakes,
        })
    }

    fn convert_snake(
        s: &crate::models::Battlesnake,
        w: usize,
        h: usize,
    ) -> FastSnake {
        let mut fs = FastSnake::empty();
        if s.is_eliminated() || s.body.is_empty() {
            fs.alive = false;
            return fs;
        }
        let len = s.body.len().min(MAX_CELLS);
        let mut mask = 0u128;
        for (seg_idx, coord) in s.body.iter().take(len).enumerate() {
            if coord.x >= 0
                && coord.y >= 0
                && (coord.x as usize) < w
                && (coord.y as usize) < h
            {
                let c = ((coord.y as usize) * w + (coord.x as usize)) as u8;
                fs.body[seg_idx] = c;
                mask |= 1u128 << c;
            } else {
                fs.body[seg_idx] = OOB_CELL;
            }
        }
        fs.body_mask = mask;
        fs.head_idx = 0;
        fs.len = len as u8;
        fs.health = s.health.min(100) as u8;
        fs.alive = true;
        fs
    }

    fn compute_geometry_masks(width: u8, height: u8) -> (u128, u128, u128, u128) {
        let w = width as usize;
        let h = height as usize;
        let total = w * h;
        let board_mask = if total >= MAX_CELLS {
            u128::MAX
        } else {
            (1u128 << total) - 1
        };
        let mut not_left_col = 0u128;
        let mut not_right_col = 0u128;
        let mut even_mask = 0u128;
        for y in 0..h {
            for x in 0..w {
                let bit = 1u128 << (y * w + x);
                if x > 0 {
                    not_left_col |= bit;
                }
                if x + 1 < w {
                    not_right_col |= bit;
                }
                if (x + y) & 1 == 0 {
                    even_mask |= bit;
                }
            }
        }
        (board_mask, not_left_col, not_right_col, even_mask)
    }

    /// Reconstructs a full `Board` using `snake_ids` (used only when bridging to
    /// legacy `Board`-only code).
    pub fn to_board(&self, snake_ids: &[String]) -> Board {
        let w = self.width as usize;
        let mut food = Vec::new();
        let mut fm = self.food_mask;
        while fm != 0 {
            let idx = fm.trailing_zeros() as usize;
            fm &= fm - 1;
            food.push(Coord {
                x: (idx % w) as i32,
                y: (idx / w) as i32,
            });
        }

        let mut snakes = Vec::with_capacity(self.num_snakes as usize);
        for i in 0..self.num_snakes as usize {
            let fs = &self.snakes[i];
            let id = snake_ids
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("snake_{}", i));
            let mut body = Vec::with_capacity(fs.len as usize);
            for seg in 0..fs.len as usize {
                let c = fs.segment(seg);
                if (c as usize) < MAX_CELLS {
                    body.push(Coord {
                        x: ((c as usize) % w) as i32,
                        y: ((c as usize) / w) as i32,
                    });
                } else {
                    body.push(Coord { x: -1, y: -1 });
                }
            }
            let head = body.first().cloned().unwrap_or_else(Coord::default);
            snakes.push(crate::models::Battlesnake {
                id: id.clone(),
                name: id,
                health: fs.health as u32,
                body,
                head,
                length: fs.len as u32,
                latency: String::new(),
                shout: None,
                eliminated_cause: if fs.alive {
                    None
                } else {
                    Some("DED".to_string())
                },
            });
        }

        Board {
            height: self.height as u32,
            width: self.width as u32,
            food,
            snakes,
            hazards: Vec::new(),
            winner: None,
        }
    }

    #[inline(always)]
    pub fn cell_xy(&self, cell: u8) -> (usize, usize) {
        let c = cell as usize;
        let w = self.width as usize;
        (c % w, c / w)
    }

    #[inline(always)]
    pub fn xy_cell(&self, x: usize, y: usize) -> u8 {
        (y * (self.width as usize) + x) as u8
    }

    /// 4-directional bitboard dilation in 4 bitwise instructions.
    #[inline(always)]
    pub fn dilate(&self, bb: u128) -> u128 {
        let w = self.width as u32;
        let up = (bb << w) & self.board_mask;
        let down = bb >> w;
        let left = (bb & self.not_left_col) >> 1;
        let right = (bb & self.not_right_col) << 1;
        up | down | left | right
    }

    #[inline]
    pub fn end_state(&self) -> FastEndState {
        let mut alive_count = 0u8;
        let mut last_alive = 0u8;
        for i in 0..self.num_snakes as usize {
            if self.snakes[i].alive {
                alive_count += 1;
                last_alive = i as u8;
                if alive_count > 1 {
                    return FastEndState::Playing;
                }
            }
        }
        if alive_count == 1 {
            FastEndState::Winner(last_alive)
        } else {
            FastEndState::Tie
        }
    }

    #[inline]
    pub fn is_terminal(&self) -> bool {
        self.end_state().is_terminal()
    }

    /// Returns `(valid_dir_indices, count)` matching `Board::get_valid_moves`
    /// in exact `utils::DIRECTIONS` order (`UP, DOWN, LEFT, RIGHT`).
    #[inline]
    pub fn valid_moves(&self, snake_idx: usize) -> ([u8; 4], usize) {
        let mut out = [0u8; 4];
        if snake_idx >= self.num_snakes as usize || !self.snakes[snake_idx].alive {
            return (out, 0);
        }
        let me = &self.snakes[snake_idx];
        let head = me.head();
        if (head as usize) >= MAX_CELLS {
            return (out, 0);
        }
        let my_len = me.len;

        let mut blocked = 0u128;
        for j in 0..self.num_snakes as usize {
            let other = &self.snakes[j];
            if !other.alive || other.len == 0 {
                continue;
            }
            let mut m = other.non_tail_mask();
            // Moving into a shorter/equal rival's current head is allowed as long as
            // no other body segment of that rival also occupies the head cell (spawn stack).
            if j != snake_idx && other.len <= my_len {
                let oh = other.head();
                let head_stacked = other.len >= 2 && oh == other.segment(1);
                if !head_stacked && (oh as usize) < MAX_CELLS {
                    m &= !(1u128 << oh);
                }
            }
            blocked |= m;
        }

        let w = self.width;
        let h = self.height;
        let x = head % w;
        let y = head / w;
        let mut count = 0usize;

        // UP (idx 0): y + 1 < h
        if y + 1 < h && (blocked & (1u128 << (head + w))) == 0 {
            out[count] = utils::UP_IDX as u8;
            count += 1;
        }
        // DOWN (idx 1): y > 0
        if y > 0 && (blocked & (1u128 << (head - w))) == 0 {
            out[count] = utils::DOWN_IDX as u8;
            count += 1;
        }
        // LEFT (idx 2): x > 0
        if x > 0 && (blocked & (1u128 << (head - 1))) == 0 {
            out[count] = utils::LEFT_IDX as u8;
            count += 1;
        }
        // RIGHT (idx 3): x + 1 < w
        if x + 1 < w && (blocked & (1u128 << (head + 1))) == 0 {
            out[count] = utils::RIGHT_IDX as u8;
            count += 1;
        }

        (out, count)
    }

    /// Executes a simultaneous turn given `(snake_idx, dir_idx)` pairs.
    #[inline]
    pub fn execute_turn(&mut self, moves: &[(usize, u8)]) -> FastEndState {
        let end = self.end_state();
        if end.is_terminal() {
            return end;
        }

        let n = self.num_snakes as usize;
        let mut pre_alive = [false; MAX_SNAKES];
        let mut oob = [false; MAX_SNAKES];
        let mut all_non_head = 0u128;

        for i in 0..n {
            pre_alive[i] = self.snakes[i].alive;
        }

        for &(s_idx, dir_idx) in moves {
            if s_idx < n && self.snakes[s_idx].alive {
                let (is_oob, nh_mask) =
                    self.snakes[s_idx].step_move(dir_idx, self.width, self.height);
                oob[s_idx] = is_oob;
                all_non_head |= nh_mask;
            }
        }

        // If an alive snake wasn't in `moves`, still include its non-head body segments.
        for i in 0..n {
            if pre_alive[i] && !moves.iter().any(|&(idx, _)| idx == i) {
                let s = &self.snakes[i];
                for seg in 1..s.len as usize {
                    let c = s.segment(seg);
                    if (c as usize) < MAX_CELLS {
                        all_non_head |= 1u128 << c;
                    }
                }
            }
        }

        // Reduce health of all alive snakes.
        for i in 0..n {
            if pre_alive[i] {
                self.snakes[i].health = self.snakes[i].health.saturating_sub(1);
            }
        }

        // Simultaneous collision evaluation against post-move board.
        let mut eliminated = [false; MAX_SNAKES];
        for i in 0..n {
            if !pre_alive[i] {
                continue;
            }
            if oob[i] {
                eliminated[i] = true;
                continue;
            }
            let hi = self.snakes[i].head();
            if (hi as usize) >= MAX_CELLS {
                eliminated[i] = true;
                continue;
            }
            // Checks both self-collision and all enemy body collisions in one bitwise AND.
            if (all_non_head & (1u128 << hi)) != 0 {
                eliminated[i] = true;
                continue;
            }
            // Head-to-head resolution against all other alive snakes.
            let len_i = self.snakes[i].len;
            for j in 0..n {
                if j == i || !pre_alive[j] || oob[j] {
                    continue;
                }
                if self.snakes[j].head() == hi && self.snakes[j].len >= len_i {
                    eliminated[i] = true;
                    break;
                }
            }
        }

        for i in 0..n {
            if eliminated[i] {
                self.snakes[i].alive = false;
            }
        }

        // Surviving snakes eat food before starvation checks.
        let mut eaten_food = 0u128;
        for i in 0..n {
            if !self.snakes[i].alive {
                continue;
            }
            let hbit = 1u128 << self.snakes[i].head();
            if (self.food_mask & hbit) != 0 {
                eaten_food |= hbit;
                self.snakes[i].feed();
            }
        }
        self.food_mask &= !eaten_food;

        // Starvation check.
        for i in 0..n {
            if self.snakes[i].alive && self.snakes[i].health == 0 {
                self.snakes[i].alive = false;
            }
        }

        self.end_state()
    }

    /// Computes a 64-bit Zobrist hash of the complete playable board state
    /// (food, alive snakes, health, length, and ordered body segments).
    pub fn zobrist_hash(&self) -> u64 {
        let mut h: u64 = ((self.width as u64) << 8) ^ (self.height as u64);

        let mut fm = self.food_mask;
        while fm != 0 {
            let cell = fm.trailing_zeros() as usize;
            fm &= fm - 1;
            h ^= ZOBRIST.food[cell];
        }

        for s in 0..self.num_snakes as usize {
            let snake = &self.snakes[s];
            if !snake.alive {
                continue;
            }
            h ^= ZOBRIST.snake_alive[s];
            h ^= ZOBRIST.snake_health[s][snake.health.min(100) as usize];
            h ^= ZOBRIST.snake_len[s][snake.len as usize];
            for seg in 0..snake.len as usize {
                let c = snake.segment(seg) as usize;
                if c < MAX_CELLS {
                    h ^= ZOBRIST.snake_body[s][c]
                        .wrapping_mul(ZOBRIST.seg_order[seg] | 1);
                }
            }
        }

        h
    }

    /// Exact structural equality check to guard against Zobrist hash collisions.
    pub fn matches_state(&self, other: &FastBoard) -> bool {
        if self.width != other.width
            || self.height != other.height
            || self.food_mask != other.food_mask
            || self.num_snakes != other.num_snakes
        {
            return false;
        }
        for s in 0..self.num_snakes as usize {
            let a = &self.snakes[s];
            let b = &other.snakes[s];
            if a.alive != b.alive {
                return false;
            }
            if !a.alive {
                continue;
            }
            if a.health != b.health
                || a.len != b.len
                || a.body_mask != b.body_mask
            {
                return false;
            }
            for seg in 0..a.len as usize {
                if a.segment(seg) != b.segment(seg) {
                    return false;
                }
            }
        }
        true
    }

    /// Builds a per-turn vacate schedule for time-aware BFS:
    /// `vacate[c]` is the minimum step `d >= 1` at which cell `c` becomes passable
    /// (assuming snakes don't eat). Stacked tails and spawn stacks are handled
    /// automatically because `max(len - seg_idx)` keeps the latest vacating segment.
    pub fn vacate_schedule(&self) -> VacateSchedule {
        let mut vacate = [0u8; MAX_CELLS];
        let mut occupied = 0u128;
        let mut max_vacate = 0u8;

        for s in 0..self.num_snakes as usize {
            let snake = &self.snakes[s];
            if !snake.alive || snake.len == 0 {
                continue;
            }
            let l = snake.len as usize;
            for seg in 0..l {
                let c = snake.segment(seg) as usize;
                if c < MAX_CELLS {
                    let v = (l - seg).min(MAX_CELLS - 1) as u8;
                    if v > vacate[c] {
                        vacate[c] = v;
                    }
                    if v > max_vacate {
                        max_vacate = v;
                    }
                    occupied |= 1u128 << c;
                }
            }
        }

        let mut unlock_at = [0u128; MAX_CELLS];
        let mut occ = occupied;
        while occ != 0 {
            let c = occ.trailing_zeros() as usize;
            occ &= occ - 1;
            let v = vacate[c] as usize;
            if v < MAX_CELLS {
                unlock_at[v] |= 1u128 << c;
            }
        }

        VacateSchedule {
            passable_0: self.board_mask & !occupied,
            unlock_at,
            vacate,
            max_vacate,
        }
    }

    /// Runs a time-aware (vacate-turn) bitboard wavefront BFS starting from `start_mask`.
    /// At step `d` (`1..=127`), cells with `vacate[c] <= d` are unlocked and passable.
    /// Returns `(dist, visited_excluding_start)` where `dist[c] == u8::MAX` if unreachable.
    pub fn time_aware_bfs(
        &self,
        start_mask: u128,
        schedule: &VacateSchedule,
    ) -> ([u8; MAX_CELLS], u128) {
        let mut dist = [u8::MAX; MAX_CELLS];
        if start_mask == 0 {
            return (dist, 0);
        }

        let mut s = start_mask;
        while s != 0 {
            let c = s.trailing_zeros() as usize;
            s &= s - 1;
            dist[c] = 0;
        }

        let mut passable = schedule.passable_0;
        let mut visited = start_mask;
        let mut frontier = start_mask;
        let mut step: usize = 0;

        while frontier != 0 && step < MAX_CELLS - 1 {
            step += 1;
            if step <= schedule.max_vacate as usize {
                passable |= schedule.unlock_at[step];
            }
            let mut next = self.dilate(frontier) & passable & !visited;
            visited |= next;
            frontier = next;
            let d = step as u8;
            while next != 0 {
                let c = next.trailing_zeros() as usize;
                next &= next - 1;
                dist[c] = d;
            }
        }

        (dist, visited & !start_mask)
    }

    /// Standard static bitboard flood-fill matching `floodfill::floodfill` semantics:
    /// treats all alive snake bodies as barriers and returns `reachable_open + body_len`.
    pub fn static_floodfill(&self, snake_idx: usize) -> usize {
        if snake_idx >= self.num_snakes as usize || !self.snakes[snake_idx].alive {
            return 0;
        }
        let target = &self.snakes[snake_idx];
        if target.len == 0 || (target.head() as usize) >= MAX_CELLS {
            return 0;
        }

        let mut barriers = 0u128;
        for i in 0..self.num_snakes as usize {
            if self.snakes[i].alive {
                barriers |= self.snakes[i].body_mask;
            }
        }
        let open = self.board_mask & !barriers;
        let start = 1u128 << target.head();
        let mut visited = start;
        let mut frontier = start;

        while frontier != 0 {
            let next = self.dilate(frontier) & open & !visited;
            visited |= next;
            frontier = next;
        }

        ((visited & !start).count_ones() as usize) + (target.len as usize)
    }

    /// Computes articulation points (1-wide chokepoints / cut vertices) of the
    /// 4-connected subgraph induced by `passable` using iterative Tarjan DFS
    /// with zero heap allocations.
    pub fn articulation_points(&self, passable: u128) -> u128 {
        if passable == 0 {
            return 0;
        }

        let w = self.width as usize;
        let h = self.height as usize;
        let mut disc = [0u8; MAX_CELLS];
        let mut low = [0u8; MAX_CELLS];
        let mut parent = [OOB_CELL; MAX_CELLS];
        let mut child_count = [0u8; MAX_CELLS];
        let mut next_dir = [0u8; MAX_CELLS];
        let mut stack = [0u8; MAX_CELLS];

        let mut art_mask = 0u128;
        let mut timer: u8 = 0;

        let mut remaining = passable;
        while remaining != 0 {
            let root = remaining.trailing_zeros() as usize;
            if disc[root] != 0 {
                remaining &= remaining - 1;
                continue;
            }

            timer += 1;
            disc[root] = timer;
            low[root] = timer;
            parent[root] = OOB_CELL;
            child_count[root] = 0;
            next_dir[root] = 0;

            let mut sp: usize = 1;
            stack[0] = root as u8;

            while sp > 0 {
                let u = stack[sp - 1] as usize;
                let d = next_dir[u];
                if d < 4 {
                    next_dir[u] = d + 1;
                    let ux = u % w;
                    let uy = u / w;
                    let v_opt = match d {
                        0 => if uy + 1 < h { Some(u + w) } else { None },
                        1 => if uy > 0 { Some(u - w) } else { None },
                        2 => if ux > 0 { Some(u - 1) } else { None },
                        _ => if ux + 1 < w { Some(u + 1) } else { None },
                    };
                    if let Some(v) = v_opt {
                        if (passable & (1u128 << v)) == 0 {
                            continue;
                        }
                        if disc[v] == 0 {
                            parent[v] = u as u8;
                            child_count[u] += 1;
                            timer += 1;
                            disc[v] = timer;
                            low[v] = timer;
                            child_count[v] = 0;
                            next_dir[v] = 0;
                            stack[sp] = v as u8;
                            sp += 1;
                        } else if v as u8 != parent[u] && disc[v] < low[u] {
                            low[u] = disc[v];
                        }
                    }
                } else {
                    sp -= 1;
                    remaining &= !(1u128 << u);
                    let p = parent[u];
                    if p != OOB_CELL {
                        let pu = p as usize;
                        if low[u] < low[pu] {
                            low[pu] = low[u];
                        }
                        if parent[pu] != OOB_CELL && low[u] >= disc[pu] {
                            art_mask |= 1u128 << pu;
                        }
                    } else if child_count[u] > 1 {
                        art_mask |= 1u128 << u;
                    }
                }
            }
        }

        art_mask
    }

    /// Checkerboard parity upper bound on the longest simple path starting from
    /// `head_cell` through `reachable` (which excludes `head_cell`).
    #[inline]
    pub fn parity_effective_space(&self, reachable: u128, head_cell: u8) -> u32 {
        if reachable == 0 || (head_cell as usize) >= MAX_CELLS {
            return 0;
        }
        let head_is_even = ((1u128 << head_cell) & self.even_mask) != 0;
        let even_cnt = (reachable & self.even_mask).count_ones();
        let odd_cnt = (reachable & !self.even_mask).count_ones();
        let (first_color, same_color) = if head_is_even {
            (odd_cnt, even_cnt)
        } else {
            (even_cnt, odd_cnt)
        };
        if first_color > same_color {
            2 * same_color + 1
        } else {
            2 * first_color
        }
    }
}

#[inline(always)]
pub fn dir_to_idx(dir: (i32, i32)) -> u8 {
    if dir == utils::UP {
        utils::UP_IDX as u8
    } else if dir == utils::DOWN {
        utils::DOWN_IDX as u8
    } else if dir == utils::LEFT {
        utils::LEFT_IDX as u8
    } else {
        utils::RIGHT_IDX as u8
    }
}

#[inline(always)]
pub fn idx_to_dir(idx: u8) -> (i32, i32) {
    utils::DIRECTIONS[idx as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::scenarios::{
        get_board, get_scenario, AVOID_DEATH_ADVANCED, AVOID_DEATH_GET_FOOD,
        AVOID_HEAD_TO_HEAD_DEATH, AVOID_SELF_TRAP,
    };
    use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};

    fn assert_boards_match(board: &Board, fast: &FastBoard) {
        assert_eq!(board.width as u8, fast.width);
        assert_eq!(board.height as u8, fast.height);
        assert_eq!(board.snakes.len(), fast.num_snakes as usize);

        let ids: Vec<String> = board.snakes.iter().map(|s| s.id.clone()).collect();
        assert_eq!(board.get_endstate(), fast.end_state().to_end_state(&ids));

        // Check food mask exact match.
        let mut expected_food = 0u128;
        for f in &board.food {
            expected_food |= 1u128 << (f.y as usize * board.width as usize + f.x as usize);
        }
        assert_eq!(expected_food, fast.food_mask, "food mask mismatch");

        for (i, s) in board.snakes.iter().enumerate() {
            let fs = &fast.snakes[i];
            assert_eq!(!s.is_eliminated(), fs.alive, "alive mismatch for snake {}", i);
            if !fs.alive {
                continue;
            }
            assert_eq!(s.health as u8, fs.health, "health mismatch for snake {}", i);
            assert_eq!(s.body.len(), fs.len as usize, "len mismatch for snake {}", i);
            for (seg_idx, c) in s.body.iter().enumerate() {
                let (fx, fy) = fast.cell_xy(fs.segment(seg_idx));
                assert_eq!(
                    (c.x as usize, c.y as usize),
                    (fx, fy),
                    "body seg {} mismatch for snake {}",
                    seg_idx,
                    i
                );
            }

            // Valid moves must match identically.
            let expected_moves = board.get_valid_moves(&s.id);
            let (fast_dirs, cnt) = fast.valid_moves(i);
            let fast_moves: Vec<(i32, i32)> =
                fast_dirs[..cnt].iter().map(|&d| idx_to_dir(d)).collect();
            assert_eq!(expected_moves, fast_moves, "valid_moves mismatch for snake {}", i);
        }
    }

    #[test]
    fn differential_fuzz_fast_board_vs_board() {
        let mut rng = StdRng::seed_from_u64(0x1234_5678_9ABC_DEF0);
        let scenarios = [
            get_board().board,
            get_scenario(AVOID_DEATH_GET_FOOD).board,
            get_scenario(AVOID_DEATH_ADVANCED).board,
            get_scenario(AVOID_HEAD_TO_HEAD_DEATH).board,
            get_scenario(AVOID_SELF_TRAP).board,
        ];

        for game_idx in 0..80 {
            let mut board = scenarios[game_idx % scenarios.len()].clone();
            // On half the games, test spawn-stacked bodies [c, c, c] too.
            if game_idx % 2 == 1 && board.snakes.len() >= 2 {
                let p0 = Coord { x: 2, y: 2 };
                let p1 = Coord { x: 8, y: 8 };
                board.snakes[0].head = p0.clone();
                board.snakes[0].body = vec![p0.clone(), p0.clone(), p0];
                board.snakes[0].length = 3;
                board.snakes[0].health = 100;
                board.snakes[0].eliminated_cause = None;
                board.snakes[1].head = p1.clone();
                board.snakes[1].body = vec![p1.clone(), p1.clone(), p1];
                board.snakes[1].length = 3;
                board.snakes[1].health = 100;
                board.snakes[1].eliminated_cause = None;
            }

            let mut fast = FastBoard::try_from_board(&board).unwrap();
            assert_boards_match(&board, &fast);

            for _turn in 0..80 {
                if board.is_terminal() {
                    break;
                }
                let mut ref_moves: Vec<(String, (i32, i32))> = Vec::new();
                let mut fast_moves: Vec<(usize, u8)> = Vec::new();
                for (i, s) in board.snakes.iter().enumerate() {
                    if s.is_eliminated() {
                        continue;
                    }
                    let valid = board.get_valid_moves(&s.id);
                    let dir = valid.choose(&mut rng).copied().unwrap_or(utils::UP);
                    ref_moves.push((s.id.clone(), dir));
                    fast_moves.push((i, dir_to_idx(dir)));
                }
                let ref_slices: Vec<(&str, (i32, i32))> = ref_moves
                    .iter()
                    .map(|(id, d)| (id.as_str(), *d))
                    .collect();
                board.execute_turn(&ref_slices);
                fast.execute_turn(&fast_moves);
                assert_boards_match(&board, &fast);
            }
        }
    }

    #[test]
    fn simultaneous_wall_and_body_collision_ties() {
        let mut board = get_board().board;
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

        let mut fast = FastBoard::try_from_board(&board).unwrap();
        let end = fast.execute_turn(&[
            (0, utils::UP_IDX as u8),
            (1, utils::RIGHT_IDX as u8),
        ]);
        assert_eq!(end, FastEndState::Tie);
        assert!(!fast.snakes[0].alive);
        assert!(!fast.snakes[1].alive);
    }

    #[test]
    fn zobrist_hash_matches_identical_states_and_differs_after_move() {
        let board = get_board().board;
        let f1 = FastBoard::try_from_board(&board).unwrap();
        let f2 = FastBoard::try_from_board(&board).unwrap();
        assert_eq!(f1.zobrist_hash(), f2.zobrist_hash());
        assert!(f1.matches_state(&f2));

        let mut f3 = f1;
        f3.execute_turn(&[
            (0, utils::DOWN_IDX as u8),
            (1, utils::UP_IDX as u8),
        ]);
        assert_ne!(f1.zobrist_hash(), f3.zobrist_hash());
        assert!(!f1.matches_state(&f3));
    }

    #[test]
    fn time_aware_bfs_unlocks_vacating_tail_corridor() {
        // 5x1 horizontal corridor: snake occupies (0,0)-(1,0)-(2,0)-(3,0) with head at (3,0),
        // tail at (0,0), wait — let's build a 2x2 loop where snake chases its own tail!
        // Body: H=(0,0), B1=(1,0), B2=(1,1), T=(0,1) on a 2x2 board.
        // Static BFS sees 0 reachable cells; time-aware BFS unlocks T at d=1, B2 at d=2, B1 at d=3!
        let mut board = get_board().board;
        board.width = 2;
        board.height = 2;
        board.food.clear();
        board.snakes.truncate(1);
        board.snakes[0].head = Coord { x: 0, y: 0 };
        board.snakes[0].body = vec![
            Coord { x: 0, y: 0 },
            Coord { x: 1, y: 0 },
            Coord { x: 1, y: 1 },
            Coord { x: 0, y: 1 },
        ];
        board.snakes[0].length = 4;

        let fast = FastBoard::try_from_board(&board).unwrap();
        let sched = fast.vacate_schedule();
        let head = fast.xy_cell(0, 0);
        let tail = fast.xy_cell(0, 1);
        let b2 = fast.xy_cell(1, 1);
        let b1 = fast.xy_cell(1, 0);

        let (dist, visited) = fast.time_aware_bfs(1u128 << head, &sched);
        assert_eq!(dist[tail as usize], 1);
        assert_eq!(dist[b2 as usize], 2);
        assert_eq!(dist[b1 as usize], 3);
        assert_eq!(visited.count_ones(), 3);
    }

    #[test]
    fn articulation_points_detect_single_bridge() {
        // 5x3 board where column x=2 is blocked at y=0 and y=2, leaving (2,1) as a bridge.
        let mut board = get_board().board;
        board.width = 5;
        board.height = 3;
        board.snakes.clear();
        board.food.clear();
        let fast = FastBoard::try_from_board(&board).unwrap();

        let blocked = (1u128 << fast.xy_cell(2, 0)) | (1u128 << fast.xy_cell(2, 2));
        let passable = fast.board_mask & !blocked;
        let art = fast.articulation_points(passable);

        // (2,1) must be an articulation point, plus its immediate bridge endpoints (1,1) and (3,1).
        assert_ne!(art & (1u128 << fast.xy_cell(2, 1)), 0);
        // Corner cells like (0,0) and (4,2) are NOT articulation points.
        assert_eq!(art & (1u128 << fast.xy_cell(0, 0)), 0);
        assert_eq!(art & (1u128 << fast.xy_cell(4, 2)), 0);
    }

    #[test]
    fn parity_effective_space_bounds_unbalanced_region() {
        let mut board = get_board().board;
        board.width = 3;
        board.height = 3;
        board.snakes.clear();
        board.food.clear();
        let fast = FastBoard::try_from_board(&board).unwrap();

        // Head at (0,0) [even]; reachable = {(1,0) [odd], (0,1) [odd]} -> only 1 step possible.
        let head = fast.xy_cell(0, 0);
        let reach = (1u128 << fast.xy_cell(1, 0)) | (1u128 << fast.xy_cell(0, 1));
        assert_eq!(fast.parity_effective_space(reach, head), 1);

        // Add (1,1) [even] -> 2 odd, 1 even -> 3 steps possible: (1,0)->(1,1)->(0,1).
        let reach2 = reach | (1u128 << fast.xy_cell(1, 1));
        assert_eq!(fast.parity_effective_space(reach2, head), 3);
    }
}
