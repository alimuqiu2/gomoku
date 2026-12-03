// GeminiGomoku: Standalone C++17 Freestyle 15x15 Gomoku Engine (v2: Line-Bitboard LUT)
// Features:
//  - 32-bit per-line bitboards + exact 9-cell (own8<<8 | blk8) 65536-entry pattern LUT
//  - O(1) incremental per-cell threat & score maintenance on make/unmake (~5 bit ops/cell)
//  - Dedicated VCF (Victory by Continuous Fours) solver with Zobrist TT
//  - Iterative Deepening PVS (Principal Variation Search) with Zobrist TT,
//    forced-reply handling, tactical four-extensions, killer & history heuristics.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

namespace gemini {

static constexpr int N = 15;
static constexpr int CELLS = N * N;  // 225
static constexpr int DR[4] = {0, 1, 1, 1};
static constexpr int DC[4] = {1, 0, 1, -1};
static constexpr int MAX_LINES = 96; // 1 dummy + 15 H + 15 V + 29 D1 + 29 D2 = 89

enum PatType : uint8_t {
    PAT_DEAD = 0,
    PAT_ONE = 1,
    PAT_BLOCKED_TWO = 2,
    PAT_OPEN_TWO_WEAK = 3,
    PAT_OPEN_TWO_STRONG = 4,
    PAT_BLOCKED_THREE = 5,
    PAT_OPEN_THREE = 6,
    PAT_OPEN_THREE_STRONG = 7,
    PAT_BLOCKED_FOUR = 8,
    PAT_OPEN_FOUR = 9,
    PAT_FIVE = 10
};

enum ThreatCat : uint8_t {
    CAT_NONE = 0,
    CAT_NORMAL = 1,
    CAT_OPEN_TWO_FORK = 2,   // >= 2 open-twos
    CAT_OPEN_THREE = 3,      // 1 open-three
    CAT_BLOCKED_FOUR = 4,    // 1 blocked-four (forcing!)
    CAT_DOUBLE_THREE = 5,    // >= 2 open-threes
    CAT_FOUR_THREE = 6,      // blocked-four + open-three
    CAT_OPEN_FOUR = 7,       // open-four or >= 2 blocked-fours
    CAT_WIN = 8              // immediate 5-in-a-row
};

static constexpr int INF_SCORE = 10000000;
static constexpr int MATE_SCORE = 5000000;
static constexpr int WIN_SOON_SCORE = 2000000;

// ---------------------------------------------------------------------------
// Global Precomputed Lookup Tables (initialized once)
// ---------------------------------------------------------------------------
static uint8_t g_pat_lut[65536];
static uint64_t g_zobrist[2][CELLS];
static uint64_t g_zobrist_side;
static int g_center_bonus[CELLS];

// Line geometry tables
static int g_num_lines = 1; // line 0 = dummy all-wall line (for diagonals of length < 5)
static uint32_t g_wall_bits[MAX_LINES];
static uint8_t g_cell_line[CELLS][4];
static uint8_t g_cell_bit[CELLS][4];

// Precomputed neighbor list per (cell, dir): cells within [-4..+4] excluding 0
struct LineNeighbors {
    uint8_t count;
    uint8_t pos[8];
    uint8_t bit[8];
};
static LineNeighbors g_line_nbrs[CELLS][4];

static bool g_initialized = false;

static bool has_five_in_9(const uint8_t w[9]) {
    int run = 0;
    for (int i = 0; i < 9; ++i) {
        if (w[i] == 1) {
            if (++run >= 5) return true;
        } else {
            run = 0;
        }
    }
    return false;
}

static int count_win_spots_9(uint8_t w[9]) {
    int wins = 0;
    for (int i = 0; i < 9; ++i) {
        if (w[i] == 0) {
            w[i] = 1;
            if (has_five_in_9(w)) ++wins;
            w[i] = 0;
        }
    }
    return wins;
}

static bool has_unblocked_five_window_9(const uint8_t w[9]) {
    for (int s = 0; s <= 4; ++s) {
        bool ok = true;
        for (int k = 0; k < 5; ++k) {
            if (w[s + k] == 2) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

static uint8_t classify_window_9(uint8_t w[9]) {
    if (has_five_in_9(w)) return PAT_FIVE;

    int win_spots = count_win_spots_9(w);
    if (win_spots >= 2) return PAT_OPEN_FOUR;
    if (win_spots == 1) return PAT_BLOCKED_FOUR;

    int open4_makers = 0;
    int four_makers = 0;
    for (int i = 0; i < 9; ++i) {
        if (w[i] == 0) {
            w[i] = 1;
            int ws = count_win_spots_9(w);
            if (ws >= 2) ++open4_makers;
            if (ws >= 1) ++four_makers;
            w[i] = 0;
        }
    }
    if (open4_makers >= 2) return PAT_OPEN_THREE_STRONG;
    if (open4_makers == 1) return PAT_OPEN_THREE;
    if (four_makers >= 1) return PAT_BLOCKED_THREE;

    int open3_makers = 0;
    int blocked3_makers = 0;
    for (int i = 0; i < 9; ++i) {
        if (w[i] == 0) {
            w[i] = 1;
            int sub_o4 = 0;
            int sub_f = 0;
            for (int j = 0; j < 9; ++j) {
                if (w[j] == 0) {
                    w[j] = 1;
                    int ws = count_win_spots_9(w);
                    if (ws >= 2) ++sub_o4;
                    if (ws >= 1) ++sub_f;
                    w[j] = 0;
                }
            }
            if (sub_o4 >= 1) ++open3_makers;
            else if (sub_f >= 1) ++blocked3_makers;
            w[i] = 0;
        }
    }
    if (open3_makers >= 2) return PAT_OPEN_TWO_STRONG;
    if (open3_makers == 1) return PAT_OPEN_TWO_WEAK;
    if (blocked3_makers >= 1) return PAT_BLOCKED_TWO;
    if (has_unblocked_five_window_9(w)) return PAT_ONE;
    return PAT_DEAD;
}

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void register_line(int r0, int c0, int d) {
    int r = r0, c = c0;
    int coords[N];
    int len = 0;
    while (r >= 0 && r < N && c >= 0 && c < N) {
        coords[len++] = r * N + c;
        r += DR[d];
        c += DC[d];
    }
    if (len < 5) {
        for (int i = 0; i < len; ++i) {
            g_cell_line[coords[i]][d] = 0;
            g_cell_bit[coords[i]][d] = 4;
        }
        return;
    }
    int lid = g_num_lines++;
    uint32_t valid_mask = ((1u << len) - 1u) << 4;
    g_wall_bits[lid] = ~valid_mask;
    for (int i = 0; i < len; ++i) {
        g_cell_line[coords[i]][d] = static_cast<uint8_t>(lid);
        g_cell_bit[coords[i]][d] = static_cast<uint8_t>(i + 4);
    }
}

static void init_tables() {
    if (g_initialized) return;

    // 1. Build (own8 << 8) | blk8 LUT
    uint8_t w[9];
    for (int own8 = 0; own8 < 256; ++own8) {
        for (int blk8 = 0; blk8 < 256; ++blk8) {
            int idx = (own8 << 8) | blk8;
            if (own8 & blk8) {
                g_pat_lut[idx] = PAT_DEAD;
                continue;
            }
            w[4] = 1;
            for (int k = 0; k < 4; ++k) {
                w[k] = (own8 & (1 << k)) ? 1 : ((blk8 & (1 << k)) ? 2 : 0);
            }
            for (int k = 0; k < 4; ++k) {
                w[5 + k] = (own8 & (1 << (4 + k))) ? 1 : ((blk8 & (1 << (4 + k))) ? 2 : 0);
            }
            g_pat_lut[idx] = classify_window_9(w);
        }
    }

    // 2. Build line geometry
    g_num_lines = 1;
    g_wall_bits[0] = ~0u; // dummy line: all walls
    for (int r = 0; r < N; ++r) register_line(r, 0, 0);                 // Horizontal
    for (int c = 0; c < N; ++c) register_line(0, c, 1);                 // Vertical
    for (int c = 0; c < N; ++c) register_line(0, c, 2);                 // Main diag top
    for (int r = 1; r < N; ++r) register_line(r, 0, 2);                 // Main diag left
    for (int c = 0; c < N; ++c) register_line(0, c, 3);                 // Anti diag top
    for (int r = 1; r < N; ++r) register_line(r, N - 1, 3);             // Anti diag right

    // 3. Precompute neighbor offsets along each active line
    for (int pos = 0; pos < CELLS; ++pos) {
        int r = pos / N, c = pos % N;
        for (int d = 0; d < 4; ++d) {
            LineNeighbors& ln = g_line_nbrs[pos][d];
            ln.count = 0;
            if (g_cell_line[pos][d] == 0) continue;
            for (int step = -4; step <= 4; ++step) {
                if (step == 0) continue;
                int nr = r + step * DR[d];
                int nc = c + step * DC[d];
                if (nr >= 0 && nr < N && nc >= 0 && nc < N) {
                    int npos = nr * N + nc;
                    ln.pos[ln.count] = static_cast<uint8_t>(npos);
                    ln.bit[ln.count] = g_cell_bit[npos][d];
                    ++ln.count;
                }
            }
        }
    }

    // 4. Zobrist keys & center bonus
    uint64_t seed = 0x20261201CAFEBABEULL;
    for (int c = 0; c < 2; ++c) {
        for (int i = 0; i < CELLS; ++i) {
            g_zobrist[c][i] = splitmix64(seed);
        }
    }
    g_zobrist_side = splitmix64(seed);

    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < N; ++c) {
            int dr = std::abs(r - N / 2);
            int dc = std::abs(c - N / 2);
            int dist = std::max(dr, dc);
            g_center_bonus[r * N + c] = std::max(0, 14 - 2 * dist);
        }
    }
    g_initialized = true;
}

static constexpr int PAT_SCORE[11] = {
    0,      // PAT_DEAD
    3,      // PAT_ONE
    14,     // PAT_BLOCKED_TWO
    55,     // PAT_OPEN_TWO_WEAK
    110,    // PAT_OPEN_TWO_STRONG
    95,     // PAT_BLOCKED_THREE
    520,    // PAT_OPEN_THREE
    640,    // PAT_OPEN_THREE_STRONG
    720,    // PAT_BLOCKED_FOUR
    4200,   // PAT_OPEN_FOUR
    50000   // PAT_FIVE
};

struct CellEval {
    uint8_t cat;
    int score;
};

static inline CellEval combine_patterns(const uint8_t p[4]) {
    int five = 0, o4 = 0, b4 = 0, o3 = 0, b3 = 0, o2 = 0;
    int score = 0;
    for (int d = 0; d < 4; ++d) {
        uint8_t t = p[d];
        score += PAT_SCORE[t];
        switch (t) {
            case PAT_FIVE: ++five; break;
            case PAT_OPEN_FOUR: ++o4; break;
            case PAT_BLOCKED_FOUR: ++b4; break;
            case PAT_OPEN_THREE:
            case PAT_OPEN_THREE_STRONG: ++o3; break;
            case PAT_BLOCKED_THREE: ++b3; break;
            case PAT_OPEN_TWO_WEAK:
            case PAT_OPEN_TWO_STRONG: ++o2; break;
            default: break;
        }
    }

    if (five > 0) return {CAT_WIN, score + 100000};
    if (o4 > 0 || b4 >= 2) return {CAT_OPEN_FOUR, score + 12000};
    if (b4 >= 1 && o3 >= 1) return {CAT_FOUR_THREE, score + 9500};
    if (o3 >= 2) return {CAT_DOUBLE_THREE, score + 6500};
    if (b4 >= 1) return {CAT_BLOCKED_FOUR, score + b3 * 220 + o2 * 180};
    if (o3 >= 1) return {CAT_OPEN_THREE, score + b3 * 160 + o2 * 220};
    if (o2 >= 2) return {CAT_OPEN_TWO_FORK, score + 220 + (o2 - 2) * 180 + b3 * 100};
    if (b3 >= 2) return {CAT_NORMAL, score + 140};
    if (b3 >= 1 && o2 >= 1) return {CAT_NORMAL, score + 90};
    return {score > 0 ? CAT_NORMAL : CAT_NONE, score};
}

// ---------------------------------------------------------------------------
// Transposition Tables
// ---------------------------------------------------------------------------
enum TTFlag : uint8_t {
    TT_EMPTY = 0,
    TT_EXACT = 1,
    TT_LOWER = 2,
    TT_UPPER = 3
};

struct TTEntry {
    uint64_t key;
    int32_t score;
    int16_t best_move;
    int8_t depth;
    uint8_t flag;
};

struct VCFEntry {
    uint64_t key;
    int16_t move;
    int8_t depth;
    uint8_t result; // 0=empty, 1=win, 2=fail
};

static constexpr int TT_BITS = 20;
static constexpr int TT_SIZE = 1 << TT_BITS;
static constexpr int TT_MASK = TT_SIZE - 1;

static constexpr int VCF_TT_BITS = 18;
static constexpr int VCF_TT_SIZE = 1 << VCF_TT_BITS;
static constexpr int VCF_TT_MASK = VCF_TT_SIZE - 1;

// ---------------------------------------------------------------------------
// Board & Search Engine
// ---------------------------------------------------------------------------
class Engine {
public:
    Engine() : tt_(TT_SIZE), vcf_tt_(VCF_TT_SIZE) {
        init_tables();
        clear_tables();
        reset_board();
    }

    void clear_tables() {
        std::memset(tt_.data(), 0, tt_.size() * sizeof(TTEntry));
        std::memset(vcf_tt_.data(), 0, vcf_tt_.size() * sizeof(VCFEntry));
        std::memset(history_, 0, sizeof(history_));
        std::memset(killers_, -1, sizeof(killers_));
    }

    void load_board(const int8_t* b) {
        reset_board();
        for (int pos = 0; pos < CELLS; ++pos) {
            if (b[pos] == 1) place_stone_raw(pos, 0);
            else if (b[pos] == 2) place_stone_raw(pos, 1);
        }
        recompute_all_patterns();
    }

    int search_best_move(int side, int time_limit_ms, int max_depth_limit) {
        last_nodes_ = 0;
        last_vcf_nodes_ = 0;
        last_depth_reached_ = 0;
        last_score_ = 0;
        last_found_vcf_ = false;
        time_up_ = false;
        start_time_ = std::chrono::steady_clock::now();
        time_limit_ms_ = std::max(1, time_limit_ms);

        if (stone_count_ == 0) {
            last_depth_reached_ = 1;
            return (N / 2) * N + (N / 2);
        }

        if (stone_count_ == 1) {
            int first_pos = -1;
            for (int i = 0; i < CELLS; ++i) {
                if (board_[i] != -1) { first_pos = i; break; }
            }
            int r = first_pos / N, c = first_pos % N;
            int dr = (r <= N / 2) ? 1 : -1;
            int dc = (c <= N / 2) ? 1 : -1;
            if (r == N / 2 && c == N / 2) { dr = -1; dc = -1; }
            int nr = r + dr, nc = c + dc;
            if (nr >= 0 && nr < N && nc >= 0 && nc < N && board_[nr * N + nc] == -1) {
                last_depth_reached_ = 1;
                return nr * N + nc;
            }
        }

        const int opp = side ^ 1;

        if (cat_count_[side][CAT_WIN] > 0) {
            last_depth_reached_ = 1;
            last_score_ = MATE_SCORE;
            return find_first_cat(side, CAT_WIN);
        }

        if (cat_count_[opp][CAT_WIN] > 0) {
            int best = find_best_cat(opp, CAT_WIN, side);
            last_depth_reached_ = 1;
            last_score_ = (cat_count_[opp][CAT_WIN] >= 2) ? -MATE_SCORE + 2 : 0;
            return best;
        }

        if (cat_count_[side][CAT_OPEN_FOUR] > 0) {
            last_depth_reached_ = 2;
            last_score_ = MATE_SCORE - 2;
            return find_best_cat(side, CAT_OPEN_FOUR, side);
        }

        // Dedicated Root VCF Solver (up to 16-ply forced four-mate)
        {
            int vcf_move = -1;
            int vcf_budget = 25000;
            if (vcf_search(side, 0, 16, vcf_move, vcf_budget) && vcf_move >= 0) {
                last_found_vcf_ = true;
                last_depth_reached_ = 16;
                last_score_ = MATE_SCORE - 4;
                return vcf_move;
            }
        }

        int moves[CELLS];
        int num_moves = generate_moves(side, moves, -1, 0, true);
        if (num_moves == 0) {
            for (int i = 0; i < CELLS; ++i) {
                if (board_[i] == -1) return i;
            }
            return -1;
        }
        if (num_moves == 1) {
            last_depth_reached_ = 1;
            return moves[0];
        }

        for (int c = 0; c < 2; ++c) {
            for (int i = 0; i < CELLS; ++i) {
                history_[c][i] >>= 2;
            }
        }
        std::memset(killers_, -1, sizeof(killers_));

        int best_move = moves[0];
        int best_score = 0;
        int max_d = std::max(1, std::min(max_depth_limit, 14));

        for (int depth = 1; depth <= max_d; ++depth) {
            int alpha = -INF_SCORE;
            int beta = INF_SCORE;
            if (depth >= 4 && std::abs(best_score) < WIN_SOON_SCORE / 2) {
                alpha = best_score - 350;
                beta = best_score + 350;
            }

            int iter_best_move = best_move;
            int iter_score = search_root(side, depth, alpha, beta, moves, num_moves, iter_best_move);

            if (!time_up_ && (iter_score <= alpha || iter_score >= beta)) {
                iter_score = search_root(side, depth, -INF_SCORE, INF_SCORE, moves, num_moves, iter_best_move);
            }

            if (!time_up_) {
                best_move = iter_best_move;
                best_score = iter_score;
                last_depth_reached_ = depth;
                last_score_ = best_score;

                for (int i = 1; i < num_moves; ++i) {
                    if (moves[i] == best_move) {
                        std::memmove(&moves[1], &moves[0], i * sizeof(int));
                        moves[0] = best_move;
                        break;
                    }
                }

                if (best_score >= MATE_SCORE - 100 || best_score <= -MATE_SCORE + 100) {
                    break;
                }
            } else {
                if (depth == 1) best_move = iter_best_move;
                break;
            }

            if (elapsed_ms() * 100 >= time_limit_ms_ * 65 && depth >= 4) {
                break;
            }
        }

        return best_move;
    }

    int last_nodes() const { return last_nodes_; }
    int last_vcf_nodes() const { return last_vcf_nodes_; }
    int last_depth() const { return last_depth_reached_; }
    int last_score() const { return last_score_; }
    bool last_found_vcf() const { return last_found_vcf_; }

private:
    int8_t board_[CELLS];
    uint32_t line_bits_[MAX_LINES][2];
    uint8_t neighbor_cnt_[CELLS];
    uint8_t pat_[2][CELLS][4];
    uint8_t cat_[2][CELLS];
    int32_t cell_score_[2][CELLS];
    int32_t cat_count_[2][9];
    int32_t total_score_[2];
    uint64_t hash_;
    int stone_count_;

    std::vector<TTEntry> tt_;
    std::vector<VCFEntry> vcf_tt_;
    int32_t history_[2][CELLS];
    int16_t killers_[32][2];

    int last_nodes_ = 0;
    int last_vcf_nodes_ = 0;
    int last_depth_reached_ = 0;
    int last_score_ = 0;
    bool last_found_vcf_ = false;
    bool time_up_ = false;
    int time_limit_ms_ = 50;
    std::chrono::steady_clock::time_point start_time_;

    inline int elapsed_ms() const {
        auto now = std::chrono::steady_clock::now();
        return static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count()
        );
    }

    inline bool check_time() {
        if ((last_nodes_ & 4095) == 0) {
            if (elapsed_ms() >= time_limit_ms_) {
                time_up_ = true;
            }
        }
        return time_up_;
    }

    void reset_board() {
        std::memset(board_, -1, sizeof(board_));
        std::memset(line_bits_, 0, sizeof(line_bits_));
        std::memset(neighbor_cnt_, 0, sizeof(neighbor_cnt_));
        std::memset(pat_, 0, sizeof(pat_));
        std::memset(cat_, 0, sizeof(cat_));
        std::memset(cell_score_, 0, sizeof(cell_score_));
        std::memset(cat_count_, 0, sizeof(cat_count_));
        total_score_[0] = total_score_[1] = 0;
        hash_ = 0;
        stone_count_ = 0;
    }

    void place_stone_raw(int pos, int color) {
        board_[pos] = static_cast<int8_t>(color);
        hash_ ^= g_zobrist[color][pos];
        ++stone_count_;
        for (int d = 0; d < 4; ++d) {
            uint8_t lid = g_cell_line[pos][d];
            if (lid) line_bits_[lid][color] |= (1u << g_cell_bit[pos][d]);
        }
        int r = pos / N, c = pos % N;
        int r0 = std::max(0, r - 2), r1 = std::min(N - 1, r + 2);
        int c0 = std::max(0, c - 2), c1 = std::min(N - 1, c + 2);
        for (int nr = r0; nr <= r1; ++nr) {
            int base = nr * N;
            for (int nc = c0; nc <= c1; ++nc) {
                ++neighbor_cnt_[base + nc];
            }
        }
    }

    inline uint8_t eval_line_bit_pattern(uint8_t lid, uint8_t bit, int color) const {
        if (lid == 0) return PAT_DEAD;
        uint32_t o = line_bits_[lid][color];
        uint32_t x = line_bits_[lid][color ^ 1] | g_wall_bits[lid];
        uint32_t own8 = ((o >> (bit - 4)) & 0xFu) | (((o >> (bit + 1)) & 0xFu) << 4);
        uint32_t blk8 = ((x >> (bit - 4)) & 0xFu) | (((x >> (bit + 1)) & 0xFu) << 4);
        return g_pat_lut[(own8 << 8) | blk8];
    }

    inline void remove_cell_contribution(int pos) {
        --cat_count_[0][cat_[0][pos]];
        total_score_[0] -= cell_score_[0][pos];
        cat_[0][pos] = CAT_NONE;
        cell_score_[0][pos] = 0;

        --cat_count_[1][cat_[1][pos]];
        total_score_[1] -= cell_score_[1][pos];
        cat_[1][pos] = CAT_NONE;
        cell_score_[1][pos] = 0;
    }

    inline void update_cell_combined(int pos, int color) {
        --cat_count_[color][cat_[color][pos]];
        total_score_[color] -= cell_score_[color][pos];
        CellEval ce = combine_patterns(pat_[color][pos]);
        cat_[color][pos] = ce.cat;
        cell_score_[color][pos] = ce.score;
        ++cat_count_[color][ce.cat];
        total_score_[color] += ce.score;
    }

    void recompute_all_patterns() {
        std::memset(cat_count_, 0, sizeof(cat_count_));
        total_score_[0] = total_score_[1] = 0;
        for (int pos = 0; pos < CELLS; ++pos) {
            if (board_[pos] != -1) {
                cat_[0][pos] = cat_[1][pos] = CAT_NONE;
                cell_score_[0][pos] = cell_score_[1][pos] = 0;
                continue;
            }
            for (int color = 0; color < 2; ++color) {
                for (int d = 0; d < 4; ++d) {
                    pat_[color][pos][d] = eval_line_bit_pattern(
                        g_cell_line[pos][d], g_cell_bit[pos][d], color
                    );
                }
                CellEval ce = combine_patterns(pat_[color][pos]);
                cat_[color][pos] = ce.cat;
                cell_score_[color][pos] = ce.score;
                ++cat_count_[color][ce.cat];
                total_score_[color] += ce.score;
            }
        }
    }

    inline void refresh_affected_lines(int pos) {
        for (int d = 0; d < 4; ++d) {
            uint8_t lid = g_cell_line[pos][d];
            if (lid == 0) continue;
            uint32_t o0 = line_bits_[lid][0];
            uint32_t o1 = line_bits_[lid][1];
            uint32_t w = g_wall_bits[lid];
            uint32_t x0 = o1 | w;
            uint32_t x1 = o0 | w;
            const LineNeighbors& ln = g_line_nbrs[pos][d];
            for (uint8_t i = 0; i < ln.count; ++i) {
                uint8_t npos = ln.pos[i];
                if (board_[npos] != -1) continue;
                uint8_t bit = ln.bit[i];
                uint8_t p0 = g_pat_lut[
                    ((((o0 >> (bit - 4)) & 0xFu) | (((o0 >> (bit + 1)) & 0xFu) << 4)) << 8) |
                    (((x0 >> (bit - 4)) & 0xFu) | (((x0 >> (bit + 1)) & 0xFu) << 4))
                ];
                if (p0 != pat_[0][npos][d]) {
                    pat_[0][npos][d] = p0;
                    update_cell_combined(npos, 0);
                }
                uint8_t p1 = g_pat_lut[
                    ((((o1 >> (bit - 4)) & 0xFu) | (((o1 >> (bit + 1)) & 0xFu) << 4)) << 8) |
                    (((x1 >> (bit - 4)) & 0xFu) | (((x1 >> (bit + 1)) & 0xFu) << 4))
                ];
                if (p1 != pat_[1][npos][d]) {
                    pat_[1][npos][d] = p1;
                    update_cell_combined(npos, 1);
                }
            }
        }
    }

    void make_move(int pos, int color) {
        remove_cell_contribution(pos);
        board_[pos] = static_cast<int8_t>(color);
        hash_ ^= g_zobrist[color][pos];
        ++stone_count_;

        for (int d = 0; d < 4; ++d) {
            uint8_t lid = g_cell_line[pos][d];
            if (lid) line_bits_[lid][color] |= (1u << g_cell_bit[pos][d]);
        }

        const int r = pos / N, c = pos % N;
        const int r0 = std::max(0, r - 2), r1 = std::min(N - 1, r + 2);
        const int c0 = std::max(0, c - 2), c1 = std::min(N - 1, c + 2);
        for (int nr = r0; nr <= r1; ++nr) {
            int base = nr * N;
            for (int nc = c0; nc <= c1; ++nc) {
                ++neighbor_cnt_[base + nc];
            }
        }

        refresh_affected_lines(pos);
    }

    void unmake_move(int pos, int color) {
        board_[pos] = -1;
        hash_ ^= g_zobrist[color][pos];
        --stone_count_;

        for (int d = 0; d < 4; ++d) {
            uint8_t lid = g_cell_line[pos][d];
            if (lid) line_bits_[lid][color] &= ~(1u << g_cell_bit[pos][d]);
        }

        const int r = pos / N, c = pos % N;
        const int r0 = std::max(0, r - 2), r1 = std::min(N - 1, r + 2);
        const int c0 = std::max(0, c - 2), c1 = std::min(N - 1, c + 2);
        for (int nr = r0; nr <= r1; ++nr) {
            int base = nr * N;
            for (int nc = c0; nc <= c1; ++nc) {
                --neighbor_cnt_[base + nc];
            }
        }

        // Restore pos itself
        for (int col = 0; col < 2; ++col) {
            for (int d = 0; d < 4; ++d) {
                pat_[col][pos][d] = eval_line_bit_pattern(
                    g_cell_line[pos][d], g_cell_bit[pos][d], col
                );
            }
            CellEval ce = combine_patterns(pat_[col][pos]);
            cat_[col][pos] = ce.cat;
            cell_score_[col][pos] = ce.score;
            ++cat_count_[col][ce.cat];
            total_score_[col] += ce.score;
        }

        refresh_affected_lines(pos);
    }

    int find_first_cat(int color, uint8_t target_cat) const {
        for (int i = 0; i < CELLS; ++i) {
            if (board_[i] == -1 && cat_[color][i] == target_cat) return i;
        }
        return -1;
    }

    int find_best_cat(int target_color, uint8_t target_cat, int my_side) const {
        int best = -1;
        int best_val = -1;
        int opp = my_side ^ 1;
        for (int i = 0; i < CELLS; ++i) {
            if (board_[i] == -1 && cat_[target_color][i] == target_cat) {
                int v = cell_score_[my_side][i] + cell_score_[opp][i] + g_center_bonus[i];
                if (v > best_val) {
                    best_val = v;
                    best = i;
                }
            }
        }
        return best;
    }

    // -----------------------------------------------------------------------
    // Dedicated VCF Solver (Victory by Continuous Fours)
    // -----------------------------------------------------------------------
    bool vcf_search(int att, int depth, int max_depth, int& out_move, int& node_budget) {
        if (node_budget <= 0 || time_up_) return false;
        --node_budget;
        ++last_vcf_nodes_;

        const int def = att ^ 1;

        if (cat_count_[att][CAT_WIN] > 0) {
            out_move = find_first_cat(att, CAT_WIN);
            return true;
        }
        if (depth >= max_depth) return false;
        if (cat_count_[def][CAT_WIN] >= 2) return false;

        uint64_t key = hash_ ^ (att ? g_zobrist_side : 0ULL);
        VCFEntry& slot = vcf_tt_[key & VCF_TT_MASK];
        if (slot.key == key && slot.result != 0 && slot.depth >= max_depth - depth) {
            if (slot.result == 1) {
                out_move = slot.move;
                return true;
            }
            return false;
        }

        if (cat_count_[def][CAT_WIN] == 1) {
            int block = find_first_cat(def, CAT_WIN);
            if (cat_[att][block] < CAT_BLOCKED_FOUR) return false;
            make_move(block, att);
            bool won = false;
            if (cat_count_[att][CAT_WIN] >= 2) {
                won = true;
            } else if (cat_count_[att][CAT_WIN] == 1) {
                int reply = find_first_cat(att, CAT_WIN);
                make_move(reply, def);
                int dummy = -1;
                won = vcf_search(att, depth + 2, max_depth, dummy, node_budget);
                unmake_move(reply, def);
            }
            unmake_move(block, att);
            if (won) {
                out_move = block;
                slot = {key, static_cast<int16_t>(block), static_cast<int8_t>(max_depth - depth), 1};
                return true;
            }
            if (node_budget > 0 && !time_up_) {
                slot = {key, -1, static_cast<int8_t>(max_depth - depth), 2};
            }
            return false;
        }

        if (cat_count_[att][CAT_OPEN_FOUR] > 0) {
            int m = find_first_cat(att, CAT_OPEN_FOUR);
            out_move = m;
            slot = {key, static_cast<int16_t>(m), static_cast<int8_t>(max_depth - depth), 1};
            return true;
        }

        int cands[32];
        int cand_scores[32];
        int n_cands = 0;
        for (int i = 0; i < CELLS; ++i) {
            if (board_[i] == -1) {
                uint8_t c = cat_[att][i];
                if (c == CAT_FOUR_THREE || c == CAT_BLOCKED_FOUR) {
                    if (n_cands < 32) {
                        cands[n_cands] = i;
                        cand_scores[n_cands] = cell_score_[att][i] + (c == CAT_FOUR_THREE ? 50000 : 0);
                        ++n_cands;
                    }
                }
            }
        }
        for (int i = 1; i < n_cands; ++i) {
            int m = cands[i], s = cand_scores[i];
            int j = i - 1;
            while (j >= 0 && cand_scores[j] < s) {
                cands[j + 1] = cands[j];
                cand_scores[j + 1] = cand_scores[j];
                --j;
            }
            cands[j + 1] = m;
            cand_scores[j + 1] = s;
        }

        int max_try = std::min(n_cands, depth == 0 ? 16 : 8);
        for (int i = 0; i < max_try; ++i) {
            int m = cands[i];
            make_move(m, att);
            bool won = false;
            if (cat_count_[att][CAT_WIN] >= 2) {
                won = true;
            } else if (cat_count_[att][CAT_WIN] == 1) {
                int reply = find_first_cat(att, CAT_WIN);
                make_move(reply, def);
                int dummy = -1;
                won = vcf_search(att, depth + 2, max_depth, dummy, node_budget);
                unmake_move(reply, def);
            }
            unmake_move(m, att);
            if (won) {
                out_move = m;
                slot = {key, static_cast<int16_t>(m), static_cast<int8_t>(max_depth - depth), 1};
                return true;
            }
            if (node_budget <= 0 || time_up_) return false;
        }

        slot = {key, -1, static_cast<int8_t>(max_depth - depth), 2};
        return false;
    }

    // -----------------------------------------------------------------------
    // Static Evaluation
    // -----------------------------------------------------------------------
    int evaluate(int side) const {
        const int opp = side ^ 1;

        if (cat_count_[side][CAT_WIN] > 0) return MATE_SCORE - 10;
        if (cat_count_[opp][CAT_WIN] >= 2) return -MATE_SCORE + 12;

        if (cat_count_[opp][CAT_WIN] == 0) {
            if (cat_count_[side][CAT_OPEN_FOUR] > 0) return WIN_SOON_SCORE;
            if (cat_count_[side][CAT_FOUR_THREE] > 0) return WIN_SOON_SCORE - 200000;
            if (cat_count_[opp][CAT_OPEN_FOUR] == 0 && cat_count_[opp][CAT_FOUR_THREE] == 0) {
                if (cat_count_[side][CAT_DOUBLE_THREE] > 0) return WIN_SOON_SCORE - 500000;
            }
        }

        int my_val = (total_score_[side] * 118) / 100;
        int opp_val = total_score_[opp];

        my_val += cat_count_[side][CAT_BLOCKED_FOUR] * 320;
        my_val += cat_count_[side][CAT_OPEN_THREE] * 280;
        my_val += cat_count_[side][CAT_DOUBLE_THREE] * 1800;
        my_val += cat_count_[side][CAT_FOUR_THREE] * 2500;
        my_val += cat_count_[side][CAT_OPEN_TWO_FORK] * 160;

        opp_val += cat_count_[opp][CAT_OPEN_FOUR] * 4500;
        opp_val += cat_count_[opp][CAT_FOUR_THREE] * 3200;
        opp_val += cat_count_[opp][CAT_DOUBLE_THREE] * 1600;
        opp_val += cat_count_[opp][CAT_BLOCKED_FOUR] * 260;
        opp_val += cat_count_[opp][CAT_OPEN_THREE] * 220;
        opp_val += cat_count_[opp][CAT_OPEN_TWO_FORK] * 130;

        if (cat_count_[opp][CAT_WIN] == 1) my_val -= 1200;

        return my_val - opp_val;
    }

    // -----------------------------------------------------------------------
    // Tactical Move Generation & Ordering
    // -----------------------------------------------------------------------
    int generate_moves(int side, int* out_moves, int tt_move, int ply, bool is_root) const {
        const int opp = side ^ 1;

        if (cat_count_[side][CAT_WIN] > 0) {
            out_moves[0] = find_first_cat(side, CAT_WIN);
            return 1;
        }

        if (cat_count_[opp][CAT_WIN] > 0) {
            int cnt = 0;
            for (int i = 0; i < CELLS; ++i) {
                if (board_[i] == -1 && cat_[opp][i] == CAT_WIN) {
                    out_moves[cnt++] = i;
                }
            }
            return cnt;
        }

        if (cat_count_[side][CAT_OPEN_FOUR] > 0) {
            out_moves[0] = find_best_cat(side, CAT_OPEN_FOUR, side);
            return 1;
        }

        if (cat_count_[opp][CAT_OPEN_FOUR] > 0) {
            bool mark[CELLS];
            std::memset(mark, 0, sizeof(mark));
            for (int i = 0; i < CELLS; ++i) {
                if (board_[i] != -1) continue;
                if (cat_[side][i] >= CAT_BLOCKED_FOUR) mark[i] = true;
                if (cat_[opp][i] >= CAT_OPEN_FOUR) {
                    mark[i] = true;
                    for (int d = 0; d < 4; ++d) {
                        if (pat_[opp][i][d] >= PAT_OPEN_FOUR || pat_[opp][i][d] == PAT_BLOCKED_FOUR) {
                            const LineNeighbors& ln = g_line_nbrs[i][d];
                            for (uint8_t k = 0; k < ln.count; ++k) {
                                uint8_t npos = ln.pos[k];
                                if (board_[npos] == -1) mark[npos] = true;
                            }
                        }
                    }
                }
            }
            return collect_and_sort_marked(side, mark, out_moves, tt_move, ply, is_root ? 24 : 16);
        }

        struct ScoredMove { int pos; int score; };
        ScoredMove buf[CELLS];
        int cnt = 0;

        int k0 = (ply < 32) ? killers_[ply][0] : -1;
        int k1 = (ply < 32) ? killers_[ply][1] : -1;

        for (int i = 0; i < CELLS; ++i) {
            if (board_[i] != -1 || neighbor_cnt_[i] == 0) continue;

            int s = 0;
            if (i == tt_move) {
                s = 100000000;
            } else {
                int my_s = cell_score_[side][i];
                int opp_s = cell_score_[opp][i];
                uint8_t my_c = cat_[side][i];
                uint8_t opp_c = cat_[opp][i];

                s = (my_s * 12) / 10 + (opp_s * 11) / 10 + g_center_bonus[i];
                if (my_c >= CAT_FOUR_THREE) s += 800000;
                else if (opp_c >= CAT_FOUR_THREE) s += 650000;
                else if (my_c >= CAT_DOUBLE_THREE) s += 450000;
                else if (opp_c >= CAT_DOUBLE_THREE) s += 380000;
                else if (my_c == CAT_BLOCKED_FOUR) s += 120000;
                else if (my_c == CAT_OPEN_THREE) s += 90000;
                else if (opp_c == CAT_OPEN_THREE) s += 80000;
                else if (opp_c == CAT_BLOCKED_FOUR) s += 55000;

                if (i == k0) s += 25000;
                else if (i == k1) s += 15000;
                s += std::min(history_[side][i], 20000);
            }
            buf[cnt++] = {i, s};
        }

        int limit = is_root ? 22 : (ply <= 2 ? 16 : (ply <= 4 ? 12 : 9));
        int keep = std::min(cnt, limit);
        if (keep < cnt) {
            std::partial_sort(buf, buf + keep, buf + cnt,
                              [](const ScoredMove& a, const ScoredMove& b) {
                                  return a.score > b.score;
                              });
        } else {
            std::sort(buf, buf + cnt,
                      [](const ScoredMove& a, const ScoredMove& b) {
                          return a.score > b.score;
                      });
        }
        for (int i = 0; i < keep; ++i) out_moves[i] = buf[i].pos;
        return keep;
    }

    int collect_and_sort_marked(int side, const bool mark[CELLS], int* out_moves,
                                int tt_move, int ply, int limit) const {
        const int opp = side ^ 1;
        struct ScoredMove { int pos; int score; };
        ScoredMove buf[CELLS];
        int cnt = 0;
        for (int i = 0; i < CELLS; ++i) {
            if (!mark[i]) continue;
            int s = (i == tt_move)
                ? 100000000
                : (cell_score_[side][i] * 12) / 10 + (cell_score_[opp][i] * 13) / 10 + g_center_bonus[i]
                  + (cat_[opp][i] >= CAT_OPEN_FOUR ? 500000 : 0)
                  + (cat_[side][i] >= CAT_FOUR_THREE ? 700000 : 0)
                  + (cat_[side][i] == CAT_BLOCKED_FOUR ? 200000 : 0);
            if (ply < 32 && i == killers_[ply][0]) s += 20000;
            buf[cnt++] = {i, s};
        }
        int keep = std::min(cnt, limit);
        std::partial_sort(buf, buf + keep, buf + cnt,
                          [](const ScoredMove& a, const ScoredMove& b) {
                              return a.score > b.score;
                          });
        for (int i = 0; i < keep; ++i) out_moves[i] = buf[i].pos;
        return keep;
    }

    // -----------------------------------------------------------------------
    // Root & Recursive PVS
    // -----------------------------------------------------------------------
    int search_root(int side, int depth, int alpha, int beta,
                    const int* moves, int num_moves, int& best_move) {
        int best_score = -INF_SCORE;
        const int opp = side ^ 1;

        for (int i = 0; i < num_moves; ++i) {
            int m = moves[i];
            bool forcing = (cat_[side][m] >= CAT_BLOCKED_FOUR);
            make_move(m, side);

            int score;
            if (stone_count_ >= CELLS) {
                score = 0;
            } else {
                int next_depth = depth - 1 + (forcing ? 1 : 0);
                if (i == 0) {
                    score = -pvs(opp, next_depth, -beta, -alpha, 1, forcing);
                } else {
                    score = -pvs(opp, next_depth, -alpha - 1, -alpha, 1, forcing);
                    if (!time_up_ && score > alpha && score < beta) {
                        score = -pvs(opp, next_depth, -beta, -alpha, 1, forcing);
                    }
                }
            }

            unmake_move(m, side);
            if (time_up_) return best_score;

            if (score > best_score) {
                best_score = score;
                best_move = m;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) break;
                }
            }
        }
        return best_score;
    }

    int pvs(int side, int depth, int alpha, int beta, int ply, bool last_was_forcing) {
        ++last_nodes_;
        if (check_time()) return 0;

        if (stone_count_ >= CELLS) return 0;

        const int opp = side ^ 1;

        if (cat_count_[side][CAT_WIN] > 0) return MATE_SCORE - ply;
        if (cat_count_[opp][CAT_WIN] >= 2) return -MATE_SCORE + ply + 1;
        if (cat_count_[opp][CAT_WIN] == 0 && cat_count_[side][CAT_OPEN_FOUR] > 0) {
            return MATE_SCORE - ply - 2;
        }

        // Targeted VCF probe at ply 1 (detect opponent VCF right after our root move)
        if (ply == 1 && depth >= 1 && cat_count_[opp][CAT_WIN] == 0 &&
            (cat_count_[side][CAT_FOUR_THREE] > 0 || cat_count_[side][CAT_BLOCKED_FOUR] >= 2)) {
            int vcf_m = -1;
            int budget = 500;
            if (vcf_search(side, 0, 10, vcf_m, budget)) {
                return MATE_SCORE - ply - 6;
            }
        }

        if (depth <= 0) {
            if (ply <= 4 && cat_count_[opp][CAT_WIN] == 0 && cat_count_[side][CAT_FOUR_THREE] > 0) {
                int vcf_m = -1;
                int budget = 150;
                if (vcf_search(side, 0, 6, vcf_m, budget)) {
                    return MATE_SCORE - ply - 6;
                }
            }
            return evaluate(side);
        }

        int orig_alpha = alpha;
        uint64_t key = hash_ ^ (side ? g_zobrist_side : 0ULL);
        TTEntry& slot = tt_[key & TT_MASK];
        int tt_move = -1;
        if (slot.key == key && slot.flag != TT_EMPTY) {
            tt_move = slot.best_move;
            if (slot.depth >= depth) {
                int sc = slot.score;
                if (sc > MATE_SCORE - 1000) sc -= ply;
                else if (sc < -MATE_SCORE + 1000) sc += ply;
                if (slot.flag == TT_EXACT) return sc;
                if (slot.flag == TT_LOWER && sc >= beta) return sc;
                if (slot.flag == TT_UPPER && sc <= alpha) return sc;
            }
        }

        int moves[CELLS];
        int num_moves = generate_moves(side, moves, tt_move, ply, false);
        if (num_moves == 0) return 0;

        bool single_forced = (num_moves == 1 && cat_count_[opp][CAT_WIN] == 1);

        int best_move = moves[0];
        int best_score = -INF_SCORE;

        for (int i = 0; i < num_moves; ++i) {
            int m = moves[i];
            bool forcing = (cat_[side][m] >= CAT_BLOCKED_FOUR);
            make_move(m, side);

            int ext = 0;
            if (single_forced && ply < 16) ext = 1;
            else if (forcing && !last_was_forcing && ply < 12 && depth <= 2) ext = 1;

            int new_depth = depth - 1 + ext;

            int score;
            if (i == 0) {
                score = -pvs(opp, new_depth, -beta, -alpha, ply + 1, forcing);
            } else {
                int reduction = 0;
                if (depth >= 3 && i >= 5 && !forcing && !single_forced &&
                    cat_count_[opp][CAT_OPEN_FOUR] == 0) {
                    reduction = 1;
                }
                score = -pvs(opp, new_depth - reduction, -alpha - 1, -alpha, ply + 1, forcing);
                if (!time_up_ && reduction > 0 && score > alpha) {
                    score = -pvs(opp, new_depth, -alpha - 1, -alpha, ply + 1, forcing);
                }
                if (!time_up_ && score > alpha && score < beta) {
                    score = -pvs(opp, new_depth, -beta, -alpha, ply + 1, forcing);
                }
            }

            unmake_move(m, side);
            if (time_up_) return 0;

            if (score > best_score) {
                best_score = score;
                best_move = m;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) {
                        if (ply < 32 && killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = static_cast<int16_t>(m);
                        }
                        history_[side][m] += depth * depth * 16;
                        break;
                    }
                }
            }
        }

        if (!time_up_) {
            int store_score = best_score;
            if (store_score > MATE_SCORE - 1000) store_score += ply;
            else if (store_score < -MATE_SCORE + 1000) store_score -= ply;

            uint8_t flag = TT_EXACT;
            if (best_score <= orig_alpha) flag = TT_UPPER;
            else if (best_score >= beta) flag = TT_LOWER;

            if (slot.key != key || slot.depth <= depth) {
                slot.key = key;
                slot.score = store_score;
                slot.best_move = static_cast<int16_t>(best_move);
                slot.depth = static_cast<int8_t>(depth);
                slot.flag = flag;
            }
        }

        return best_score;
    }
};

}  // namespace gemini

extern "C" {

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

API void* gemini_create() {
    return new gemini::Engine();
}

API void gemini_destroy(void* ptr) {
    delete static_cast<gemini::Engine*>(ptr);
}

API void gemini_clear(void* ptr) {
    static_cast<gemini::Engine*>(ptr)->clear_tables();
}

API int gemini_select_move(
    void* ptr,
    const int8_t* board_225,
    int player,
    int time_limit_ms,
    int max_depth,
    int* out_stats_5
) {
    auto* eng = static_cast<gemini::Engine*>(ptr);
    eng->load_board(board_225);
    int side = (player == 1) ? 0 : 1;
    int move = eng->search_best_move(side, time_limit_ms, max_depth);
    if (out_stats_5) {
        out_stats_5[0] = eng->last_nodes();
        out_stats_5[1] = eng->last_vcf_nodes();
        out_stats_5[2] = eng->last_depth();
        out_stats_5[3] = eng->last_score();
        out_stats_5[4] = eng->last_found_vcf() ? 1 : 0;
    }
    return move;
}

}  // extern "C"
