"""
engine.py — American checkers (8x8, 32-square) core engine.

Provides:
  - Board representation on the 32 dark squares
  - Legal move generation with mandatory captures and multi-jump sequences
  - A static positional evaluation function
  - Zobrist hashing and a Transposition Table

Board encoding (per square, 0..31):
    0            -> empty
    +1 / +2      -> player 1 man / king
    -1 / -2      -> player 2 man / king
Player 1 moves "down" the board (increasing row), player 2 moves "up".
"""

import random

random.seed(42)


# Square geometry: 32 playable dark squares on an 8x8 board.

RC_TO_SQ = {}
SQ_TO_RC = {}
_idx = 0
for r in range(8):
    for c in range(8):
        if (r + c) % 2 == 1:            # dark squares only
            RC_TO_SQ[(r, c)] = _idx
            SQ_TO_RC[_idx] = (r, c)
            _idx += 1
NUM_SQUARES = 32

# Precompute, for every square and every diagonal direction, the
# single-step neighbor and the two-step jump landing square (+ the
# square that would be captured).
# Directions: 0=NE(-1,+1) 1=NW(-1,-1) 2=SE(+1,+1) 3=SW(+1,-1)
DIRS = [(-1, 1), (-1, -1), (1, 1), (1, -1)]

STEP = [[None] * 4 for _ in range(NUM_SQUARES)]      # single move target
JUMP = [[None] * 4 for _ in range(NUM_SQUARES)]      # (mid_sq, landing_sq)

for sq in range(NUM_SQUARES):
    r, c = SQ_TO_RC[sq]
    for d, (dr, dc) in enumerate(DIRS):
        nr, nc = r + dr, c + dc
        if (nr, nc) in RC_TO_SQ:
            STEP[sq][d] = RC_TO_SQ[(nr, nc)]
        jr, jc = r + 2 * dr, c + 2 * dc
        mr, mc = r + dr, c + dc
        if (jr, jc) in RC_TO_SQ and (mr, mc) in RC_TO_SQ:
            JUMP[sq][d] = (RC_TO_SQ[(mr, mc)], RC_TO_SQ[(jr, jc)])

# Men only move "forward": player 1 uses dirs {2,3} (down), player 2 uses
# dirs {0,1} (up). Kings use all four. Row regions used as ordinal features.
P1_MAN_DIRS = (2, 3)
P2_MAN_DIRS = (0, 1)
ALL_DIRS = (0, 1, 2, 3)

PROMOTION_ROW = {1: 7, -1: 0}   # row at which a man of that player promotes


def start_board():
    board = [0] * NUM_SQUARES
    for sq in range(NUM_SQUARES):
        r, _ = SQ_TO_RC[sq]
        if r <= 2:
            board[sq] = 1
        elif r >= 5:
            board[sq] = -1
    return board



# Move representation: a Move is a namedtuple-like tuple:
#   (start_sq, end_sq, captured_squares_tuple, is_king_move, becomes_king)

class Move:
    __slots__ = ("start", "end", "captured", "was_king", "becomes_king", "path")

    def __init__(self, start, end, captured, was_king, becomes_king, path):
        self.start = start
        self.end = end
        self.captured = captured        # tuple of captured square indices
        self.was_king = was_king
        self.becomes_king = becomes_king
        self.path = path                # full sequence of squares visited

    def __repr__(self):
        return f"Move({self.start}->{self.end}, cap={self.captured})"


def _man_dirs(player):
    return P1_MAN_DIRS if player > 0 else P2_MAN_DIRS


def _piece_owner(piece):
    if piece == 0:
        return 0
    return 1 if piece > 0 else -1


def _is_king(piece):
    return abs(piece) == 2


def generate_moves(board, player):
    """Return the list of legal Move objects for `player` (+1 or -1).
    Captures are mandatory (standard rule) and multi-jumps are expanded.
    A man that reaches the promotion row mid-jump-sequence stops immediately
    (common American-rules variant).

    Performance note: output (moves AND their order) is identical to the
    original implementation; the only change is that a cheap inline test
    skips the recursive jump expansion for pieces that cannot jump at all."""
    man_dirs = P1_MAN_DIRS if player > 0 else P2_MAN_DIRS
    captures = []
    for sq in range(NUM_SQUARES):
        piece = board[sq]
        if piece * player <= 0:          # empty or opponent piece
            continue
        dirs = ALL_DIRS if (piece == 2 or piece == -2) else man_dirs
        jt = JUMP[sq]
        for d in dirs:
            j = jt[d]
            if j is not None and board[j[1]] == 0 and board[j[0]] * player < 0:
                captures.extend(_find_jumps(board, sq, piece, dirs, player, frozenset()))
                break

    if captures:
        return captures

    quiets = []
    promo_row = PROMOTION_ROW[player]
    for sq in range(NUM_SQUARES):
        piece = board[sq]
        if piece * player <= 0:
            continue
        is_king = (piece == 2 or piece == -2)
        dirs = ALL_DIRS if is_king else man_dirs
        st = STEP[sq]
        for d in dirs:
            tgt = st[d]
            if tgt is not None and board[tgt] == 0:
                becomes_king = (not is_king) and SQ_TO_RC[tgt][0] == promo_row
                quiets.append(Move(sq, tgt, (), is_king, becomes_king, (sq, tgt)))
    return quiets


def _find_jumps(board, sq, piece, dirs, player, already_captured, path=None):
    """Recursively expand all maximal jump sequences from `sq`."""
    if path is None:
        path = (sq,)
    results = []
    found_further = False
    is_king_now = _is_king(piece)
    use_dirs = ALL_DIRS if is_king_now else _man_dirs(player)
    for d in use_dirs:
        j = JUMP[sq][d]
        if j is None:
            continue
        mid, land = j
        if mid in already_captured:
            continue
        mid_piece = board[mid]
        if _piece_owner(mid_piece) != -player:
            continue
        if board[land] != 0:
            continue
        found_further = True
        # Simulate the jump
        new_captured = already_captured | {mid}
        promoted_now = (not is_king_now) and SQ_TO_RC[land][0] == PROMOTION_ROW[player]
        if promoted_now:
            # Rule: turn ends immediately on promotion.
            results.append(Move(path[0], land, tuple(new_captured), is_king_now,
                                 True, path + (land,)))
            continue
        board[sq] = 0
        board[mid] = 0
        moved_piece = 2 * player if is_king_now else piece
        board[land] = moved_piece
        deeper = _find_jumps(board, land, moved_piece, dirs, player,
                              new_captured, path + (land,))
        # undo simulation
        board[land] = 0
        board[sq] = piece
        board[mid] = mid_piece
        if deeper:
            results.extend(deeper)
        else:
            results.append(Move(path[0], land, tuple(new_captured), is_king_now,
                                 False, path + (land,)))
    return results


def apply_move(board, move, player):
    """Return a NEW board with `move` applied (does not mutate input)."""
    b = board[:]
    piece = b[move.start]
    b[move.start] = 0
    for csq in move.captured:
        b[csq] = 0
    final_piece = 2 * player if (move.was_king or move.becomes_king) else piece
    b[move.end] = final_piece
    return b


def game_over(board, player_to_move):
    """A player loses if they have no legal moves."""
    moves = generate_moves(board, player_to_move)
    return len(moves) == 0



# Static evaluation (material + light positional terms), from player +1's
# perspective (negate for -1). Used both for search leaves and as an
# input feature to the move-ranking model.

MAN_VAL = 100
KING_VAL = 160

# Center squares get a small bonus; back-row occupancy is defensively useful.
_CENTER_BONUS = {}
for sq in range(NUM_SQUARES):
    r, c = SQ_TO_RC[sq]
    _CENTER_BONUS[sq] = 4 - (abs(r - 3.5) + abs(c - 3.5))


def evaluate(board):
    score = 0
    p1_back_row_men = 0
    p2_back_row_men = 0
    for sq in range(NUM_SQUARES):
        piece = board[sq]
        if piece == 0:
            continue
        r, _ = SQ_TO_RC[sq]
        if piece == 1:
            score += MAN_VAL + _CENTER_BONUS[sq] + (r * 2)          # advancement
            if r == 0:
                p1_back_row_men += 1
        elif piece == 2:
            score += KING_VAL + _CENTER_BONUS[sq]
        elif piece == -1:
            score -= MAN_VAL + _CENTER_BONUS[sq] + ((7 - r) * 2)
            if r == 7:
                p2_back_row_men += 1
        elif piece == -2:
            score -= KING_VAL + _CENTER_BONUS[sq]
    score += 3 * p1_back_row_men
    score -= 3 * p2_back_row_men
    return score



# Zobrist hashing

_rng = random.Random(12345)
ZOBRIST_TABLE = [[_rng.getrandbits(64) for _ in range(5)] for _ in range(NUM_SQUARES)]
# piece code -> index into the per-square table
_PIECE_CODE = {1: 0, 2: 1, -1: 2, -2: 3}
ZOBRIST_SIDE = _rng.getrandbits(64)


def zobrist_hash(board, player_to_move):
    h = 0
    for sq in range(NUM_SQUARES):
        p = board[sq]
        if p != 0:
            h ^= ZOBRIST_TABLE[sq][_PIECE_CODE[p]]
    if player_to_move == -1:
        h ^= ZOBRIST_SIDE
    return h



# Transposition Table

EXACT, LOWER, UPPER = 0, 1, 2


class TranspositionTable:
    def __init__(self, max_entries=500_000):
        self.table = {}
        self.max_entries = max_entries
        self.hits = 0
        self.stores = 0
        self.probes = 0

    def probe(self, key, depth, alpha, beta):
        self.probes += 1
        entry = self.table.get(key)
        if entry is None:
            return None, None
        e_depth, e_flag, e_score, e_move = entry
        best_move = e_move
        if e_depth >= depth:
            self.hits += 1
            if e_flag == EXACT:
                return e_score, best_move
            if e_flag == LOWER and e_score > alpha:
                alpha = e_score
            elif e_flag == UPPER and e_score < beta:
                beta = e_score
            if alpha >= beta:
                return e_score, best_move
        return None, best_move

    def store(self, key, depth, flag, score, best_move):
        if len(self.table) >= self.max_entries:
            self.table.clear()  # simplistic eviction for this demo
        self.table[key] = (depth, flag, score, best_move)
        self.stores += 1

    def clear_stats(self):
        self.hits = 0
        self.stores = 0
        self.probes = 0