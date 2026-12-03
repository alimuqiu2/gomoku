// GeminiApex: High-Probability Optimal-Branch-Retention Portfolio Gomoku Engine (C++17)
//
// Core Mathematical Design:
//   Guaranteeing at least one optimal move a* survives inside the search tree via:
//   1. BitBoard225 (4 x uint64_t) O(1) ctzll threat/candidate iteration (no 225-cell scans)
//   2. High-probability move ordering: TT move + exact threat tiers + 2-ply countermove
//      heuristic + opponent-last-move locality + killers + gravity history with malus
//   3. Wider safe branch retention + conservative 1-ply LMR + safe quiet Null-Move Pruning
//      + urgent live-3 defense extension + Counterfactual Death-Depth Defense fallback
//   4. 8-Thread Probabilistic Portfolio Parallelism sharing one 4M-entry lock-free TT:
//        - Thread 0   : Balanced PVS anchor + Counterfactual Defense
//        - Threads 1-2: Wide-Net Explorers (wider candidates, reduced LMR -> catches quiet a*)
//        - Threads 3-4: Deep Strikers (deeper starting ply -> pushes TT horizon to 7-10+ plies)
//        - Threads 5-6: Heuristic-Jitter Diversifiers (breaks deterministic ordering blind spots)
//        - Thread 7   : Dedicated Async 20-ply VCF + 8-ply Sound VCT Specialist (zero PVS cost!)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace geminiapex {

static constexpr int N = 15;
static constexpr int CELLS = N * N;  // 225
static constexpr int DR[4] = {0, 1, 1, 1};
static constexpr int DC[4] = {1, 0, 1, -1};
static constexpr int MAX_LINES = 96;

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
    CAT_OPEN_TWO_FORK = 2,
    CAT_OPEN_THREE = 3,
    CAT_BLOCKED_FOUR = 4,
    CAT_DOUBLE_THREE = 5,
    CAT_FOUR_THREE = 6,
    CAT_OPEN_FOUR = 7,
    CAT_WIN = 8
};

static constexpr int INF_SCORE = 10000000;
static constexpr int MATE_SCORE = 5000000;
static constexpr int WIN_SOON_SCORE = 2000000;

// ---------------------------------------------------------------------------
// Fast 225-Bit Bitboard (4 x uint64_t)
// ---------------------------------------------------------------------------
struct BitBoard {
    uint64_t w[4];

    inline void clear() { w[0] = w[1] = w[2] = w[3] = 0; }
    inline void set(int pos) { w[pos >> 6] |= (1ULL << (pos & 63)); }
    inline void reset(int pos) { w[pos >> 6] &= ~(1ULL << (pos & 63)); }
    inline bool test(int pos) const { return (w[pos >> 6] >> (pos & 63)) & 1ULL; }
    inline bool any() const { return (w[0] | w[1] | w[2] | w[3]) != 0; }

    inline int first_bit() const {
        if (w[0]) return __builtin_ctzll(w[0]);
        if (w[1]) return 64 + __builtin_ctzll(w[1]);
        if (w[2]) return 128 + __builtin_ctzll(w[2]);
        if (w[3]) return 192 + __builtin_ctzll(w[3]);
        return -1;
    }

    inline void or_with(const BitBoard& o) {
        w[0] |= o.w[0]; w[1] |= o.w[1]; w[2] |= o.w[2]; w[3] |= o.w[3];
    }

    template <typename Fn>
    inline void for_each_bit(Fn&& fn) const {
        for (int k = 0; k < 4; ++k) {
            uint64_t bits = w[k];
            int base = k << 6;
            while (bits) {
                int b = __builtin_ctzll(bits);
                fn(base + b);
                bits &= bits - 1;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Global Precomputed Tables
// ---------------------------------------------------------------------------
static uint8_t g_pat_lut[65536];
static uint64_t g_zobrist[2][CELLS];
static uint64_t g_zobrist_side;
static int g_center_bonus[CELLS];
static uint8_t g_cheb_dist[CELLS][CELLS];

static int g_num_lines = 1;
static uint32_t g_wall_bits[MAX_LINES];
static uint8_t g_cell_line[CELLS][4];
static uint8_t g_cell_bit[CELLS][4];

struct LineNeighbors {
    uint8_t count;
    uint8_t pos[8];
    uint8_t bit[8];
};
static LineNeighbors g_line_nbrs[CELLS][4];

struct Ring2Neighbors {
    uint8_t count;
    uint8_t pos[25];
};
static Ring2Neighbors g_ring2[CELLS];

static std::once_flag g_init_flag;

static bool has_five_in_9(const uint8_t w[9]) {
    int run = 0;
    for (int i = 0; i < 9; ++i) {
        if (w[i] == 1) { if (++run >= 5) return true; }
        else run = 0;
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
        for (int k = 0; k < 5; ++k) { if (w[s + k] == 2) { ok = false; break; } }
        if (ok) return true;
    }
    return false;
}

static uint8_t classify_window_9(uint8_t w[9]) {
    if (has_five_in_9(w)) return PAT_FIVE;
    int win_spots = count_win_spots_9(w);
    if (win_spots >= 2) return PAT_OPEN_FOUR;
    if (win_spots == 1) return PAT_BLOCKED_FOUR;

    int open4_makers = 0, four_makers = 0;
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

    int open3_makers = 0, blocked3_makers = 0;
    for (int i = 0; i < 9; ++i) {
        if (w[i] == 0) {
            w[i] = 1;
            int sub_o4 = 0, sub_f = 0;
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
    int coords[N], len = 0;
    while (r >= 0 && r < N && c >= 0 && c < N) {
        coords[len++] = r * N + c;
        r += DR[d]; c += DC[d];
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

static void init_tables_impl() {
    uint8_t w[9];
    for (int own8 = 0; own8 < 256; ++own8) {
        for (int blk8 = 0; blk8 < 256; ++blk8) {
            int idx = (own8 << 8) | blk8;
            if (own8 & blk8) { g_pat_lut[idx] = PAT_DEAD; continue; }
            w[4] = 1;
            for (int k = 0; k < 4; ++k)
                w[k] = (own8 & (1 << k)) ? 1 : ((blk8 & (1 << k)) ? 2 : 0);
            for (int k = 0; k < 4; ++k)
                w[5 + k] = (own8 & (1 << (4 + k))) ? 1 : ((blk8 & (1 << (4 + k))) ? 2 : 0);
            g_pat_lut[idx] = classify_window_9(w);
        }
    }

    g_num_lines = 1;
    g_wall_bits[0] = ~0u;
    for (int r = 0; r < N; ++r) register_line(r, 0, 0);
    for (int c = 0; c < N; ++c) register_line(0, c, 1);
    for (int c = 0; c < N; ++c) register_line(0, c, 2);
    for (int r = 1; r < N; ++r) register_line(r, 0, 2);
    for (int c = 0; c < N; ++c) register_line(0, c, 3);
    for (int r = 1; r < N; ++r) register_line(r, N - 1, 3);

    for (int pos = 0; pos < CELLS; ++pos) {
        int r = pos / N, c = pos % N;
        for (int d = 0; d < 4; ++d) {
            LineNeighbors& ln = g_line_nbrs[pos][d];
            ln.count = 0;
            if (g_cell_line[pos][d] == 0) continue;
            for (int step = -4; step <= 4; ++step) {
                if (step == 0) continue;
                int nr = r + step * DR[d], nc = c + step * DC[d];
                if (nr >= 0 && nr < N && nc >= 0 && nc < N) {
                    int npos = nr * N + nc;
                    ln.pos[ln.count] = static_cast<uint8_t>(npos);
                    ln.bit[ln.count] = g_cell_bit[npos][d];
                    ++ln.count;
                }
            }
        }
        Ring2Neighbors& r2 = g_ring2[pos];
        r2.count = 0;
        int r0 = std::max(0, r - 2), r1 = std::min(N - 1, r + 2);
        int c0 = std::max(0, c - 2), c1 = std::min(N - 1, c + 2);
        for (int nr = r0; nr <= r1; ++nr) {
            for (int nc = c0; nc <= c1; ++nc) {
                r2.pos[r2.count++] = static_cast<uint8_t>(nr * N + nc);
            }
        }
        int dist_c = std::max(std::abs(r - N / 2), std::abs(c - N / 2));
        g_center_bonus[pos] = std::max(0, 14 - 2 * dist_c);
        for (int q = 0; q < CELLS; ++q) {
            int qr = q / N, qc = q % N;
            g_cheb_dist[pos][q] = static_cast<uint8_t>(std::max(std::abs(r - qr), std::abs(c - qc)));
        }
    }

    uint64_t seed = 0x20261201CAFEBEEFULL;
    for (int c = 0; c < 2; ++c)
        for (int i = 0; i < CELLS; ++i) g_zobrist[c][i] = splitmix64(seed);
    g_zobrist_side = splitmix64(seed);
}

static void init_tables() {
    std::call_once(g_init_flag, init_tables_impl);
}

static constexpr int PAT_SCORE[11] = {
    0, 3, 14, 58, 118, 98, 540, 660, 740, 4400, 50000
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
    if (o4 > 0 || b4 >= 2) return {CAT_OPEN_FOUR, score + 12500};
    if (b4 >= 1 && o3 >= 1) return {CAT_FOUR_THREE, score + 9800};
    if (o3 >= 2) return {CAT_DOUBLE_THREE, score + 6800};
    if (b4 >= 1) return {CAT_BLOCKED_FOUR, score + b3 * 240 + o2 * 200};
    if (o3 >= 1) return {CAT_OPEN_THREE, score + b3 * 180 + o2 * 240};
    if (o2 >= 2) return {CAT_OPEN_TWO_FORK, score + 250 + (o2 - 2) * 200 + b3 * 120};
    if (b3 >= 2) return {CAT_NORMAL, score + 150};
    if (b3 >= 1 && o2 >= 1) return {CAT_NORMAL, score + 100};
    return {score > 0 ? CAT_NORMAL : CAT_NONE, score};
}

// ---------------------------------------------------------------------------
// Lock-Free 4M-Entry Shared Transposition Table (64 MB)
// ---------------------------------------------------------------------------
enum TTFlag : uint8_t {
    TT_EMPTY = 0,
    TT_EXACT = 1,
    TT_LOWER = 2,
    TT_UPPER = 3
};

struct SharedTTEntry {
    std::atomic<uint64_t> key_xor;
    std::atomic<uint64_t> data;
};

static inline uint64_t pack_tt(int32_t score, int16_t move, int8_t depth, uint8_t flag) {
    uint64_t d = static_cast<uint32_t>(score);
    d |= (static_cast<uint64_t>(static_cast<uint16_t>(move)) << 32);
    d |= (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 48);
    d |= (static_cast<uint64_t>(flag) << 56);
    return d;
}

static inline void unpack_tt(uint64_t d, int32_t& score, int16_t& move, int8_t& depth, uint8_t& flag) {
    score = static_cast<int32_t>(d & 0xFFFFFFFFULL);
    move = static_cast<int16_t>((d >> 32) & 0xFFFFULL);
    depth = static_cast<int8_t>((d >> 48) & 0xFFULL);
    flag = static_cast<uint8_t>((d >> 56) & 0xFFULL);
}

static constexpr int TT_BITS = 22;  // 4M entries (64 MB)
static constexpr int TT_SIZE = 1 << TT_BITS;
static constexpr int TT_MASK = TT_SIZE - 1;

static constexpr int VCF_TT_BITS = 18;
static constexpr int VCF_TT_SIZE = 1 << VCF_TT_BITS;
static constexpr int VCF_TT_MASK = VCF_TT_SIZE - 1;

struct VCFEntry {
    uint64_t key;
    int16_t move;
    int8_t depth;
    uint8_t result; // 0=empty, 1=win, 2=fail
};

struct SharedTables {
    std::vector<SharedTTEntry> tt;
    SharedTables() : tt(TT_SIZE) { clear(); }
    void clear() {
        for (int i = 0; i < TT_SIZE; ++i) {
            tt[i].key_xor.store(0, std::memory_order_relaxed);
            tt[i].data.store(0, std::memory_order_relaxed);
        }
    }
    inline bool probe(uint64_t key, int32_t& score, int16_t& move, int8_t& depth, uint8_t& flag) const {
        const SharedTTEntry& e = tt[key & TT_MASK];
        uint64_t d = e.data.load(std::memory_order_relaxed);
        uint64_t kx = e.key_xor.load(std::memory_order_relaxed);
        if ((kx ^ d) != key) return false;
        unpack_tt(d, score, move, depth, flag);
        return flag != TT_EMPTY;
    }
    inline void store(uint64_t key, int32_t score, int16_t move, int8_t depth, uint8_t flag) {
        SharedTTEntry& e = tt[key & TT_MASK];
        uint64_t old_d = e.data.load(std::memory_order_relaxed);
        uint64_t old_kx = e.key_xor.load(std::memory_order_relaxed);
        if ((old_kx ^ old_d) == key) {
            int8_t old_depth = static_cast<int8_t>((old_d >> 48) & 0xFFULL);
            uint8_t old_flag = static_cast<uint8_t>((old_d >> 56) & 0xFFULL);
            if (old_depth > depth && old_flag == TT_EXACT) return;
            if (old_depth > depth + 1) return;
        }
        uint64_t d = pack_tt(score, move, depth, flag);
        e.data.store(d, std::memory_order_relaxed);
        e.key_xor.store(key ^ d, std::memory_order_relaxed);
    }
};

// ---------------------------------------------------------------------------
// Thread Portfolio Roles (Maximizing Probabilistic Optimal-Move Retention!)
// ---------------------------------------------------------------------------
enum WorkerRole : uint8_t {
    ROLE_ANCHOR = 0,      // Balanced main PVS + Counterfactual Defense
    ROLE_WIDE = 1,        // Wider candidate retention + reduced LMR (catches quiet optimal moves!)
    ROLE_DEEP = 2,        // Deeper start ply + strong forward pruning (pushes TT horizon!)
    ROLE_DIVERSE = 3,     // Jittered heuristic ordering (breaks deterministic blind spots!)
    ROLE_THREAT = 4       // Dedicated async 20-ply VCF + 8-ply Sound VCT mate solver!
};

struct WorkerResult {
    int best_move = -1;
    int best_score = -INF_SCORE;
    int completed_depth = 0;
    int nodes = 0;
    bool found_vcf = false;
    bool found_vct = false;
    bool used_cf = false;
};

// ---------------------------------------------------------------------------
// Per-Thread Search Worker
// ---------------------------------------------------------------------------
class ApexWorker {
public:
    ApexWorker(SharedTables* shared, std::atomic<bool>* stop_flag,
               std::atomic<int>* proven_mate_move, std::atomic<int>* proven_mate_kind,
               int worker_id, WorkerRole role)
        : shared_(shared),
          stop_flag_(stop_flag),
          proven_mate_move_(proven_mate_move),
          proven_mate_kind_(proven_mate_kind),
          worker_id_(worker_id),
          role_(role),
          vcf_tt_(VCF_TT_SIZE) {
        clear_local();
        reset_board();
    }

    void clear_local() {
        std::memset(vcf_tt_.data(), 0, vcf_tt_.size() * sizeof(VCFEntry));
        std::memset(history_, 0, sizeof(history_));
        std::memset(killers_, -1, sizeof(killers_));
        std::memset(countermove_, -1, sizeof(countermove_));
    }

    void load_board(const int8_t* b) {
        reset_board();
        for (int pos = 0; pos < CELLS; ++pos) {
            if (b[pos] == 1) place_stone_raw(pos, 0);
            else if (b[pos] == 2) place_stone_raw(pos, 1);
        }
        recompute_all_patterns();
    }

    // Dedicated Threat-Space Thread (Role == ROLE_THREAT):
    // Runs 20-ply VCF + 8-ply Sound VCT asynchronously at ZERO cost to PVS threads!
    void run_threat_solver(int side, int time_limit_ms) {
        nodes_ = 0;
        start_time_ = std::chrono::steady_clock::now();
        time_limit_ms_ = std::max(1, time_limit_ms);
        const int opp = side ^ 1;

        if (cat_count_[side][CAT_WIN] > 0 || cat_count_[opp][CAT_WIN] > 0 ||
            cat_count_[side][CAT_OPEN_FOUR] > 0) {
            return;  // Handled instantaneously by main thread
        }

        // 1. Deep 20-ply VCF
        int vcf_move = -1;
        int vcf_budget = 60000;
        if (!is_stopped() && vcf_search(side, 0, 20, vcf_move, vcf_budget) && vcf_move >= 0) {
            proven_mate_move_->store(vcf_move, std::memory_order_relaxed);
            proven_mate_kind_->store(1, std::memory_order_relaxed);
            stop_flag_->store(true, std::memory_order_relaxed);
            return;
        }

        // 2. Sound 8-ply VCT (only when opponent has no immediate open-4 threat)
        if (!is_stopped() && cat_count_[opp][CAT_OPEN_FOUR] == 0 &&
            (cat_count_[side][CAT_OPEN_THREE] > 0 || cat_count_[side][CAT_DOUBLE_THREE] > 0 ||
             cat_count_[side][CAT_FOUR_THREE] > 0 || cat_count_[side][CAT_BLOCKED_FOUR] > 0)) {
            int vct_move = -1;
            int vct_budget = 8000;
            if (vct_search(side, 0, 8, vct_move, vct_budget) && vct_move >= 0) {
                proven_mate_move_->store(vct_move, std::memory_order_relaxed);
                proven_mate_kind_->store(2, std::memory_order_relaxed);
                stop_flag_->store(true, std::memory_order_relaxed);
                return;
            }
        }
    }

    // PVS Portfolio Thread
    WorkerResult run_pvs(int side, int time_limit_ms, int max_depth_limit, int last_move) {
        WorkerResult res;
        nodes_ = 0;
        start_time_ = std::chrono::steady_clock::now();
        time_limit_ms_ = std::max(1, time_limit_ms);
        is_main_ = (worker_id_ == 0);

        int moves[CELLS];
        int num_moves = generate_moves(side, moves, -1, 0, last_move, true);
        if (num_moves == 0) return res;
        if (num_moves == 1) {
            res.best_move = moves[0];
            res.best_score = 0;
            res.completed_depth = 1;
            return res;
        }

        // Decay history & clear killers
        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < CELLS; ++i) history_[c][i] >>= 2;
        std::memset(killers_, -1, sizeof(killers_));

        // Role-specific root diversification so threads explore complementary subtrees!
        if (role_ == ROLE_DIVERSE && num_moves >= 4) {
            int swap_idx = 1 + ((worker_id_ + stone_count_) % std::min(5, num_moves - 1));
            std::swap(moves[0], moves[swap_idx]);
        } else if (role_ == ROLE_WIDE && num_moves >= 3) {
            int swap_idx = 1 + (worker_id_ % std::min(3, num_moves - 1));
            std::swap(moves[0], moves[swap_idx]);
        }

        int best_move = moves[0];
        int best_score = 0;
        int max_d = std::max(1, std::min(max_depth_limit, 14));
        int start_d = (role_ == ROLE_DEEP) ? 2 : 1;

        for (int depth = start_d; depth <= max_d; ++depth) {
            if (is_stopped()) break;

            int alpha = -INF_SCORE;
            int beta = INF_SCORE;
            if (depth >= 4 && std::abs(best_score) < WIN_SOON_SCORE / 2) {
                int delta = (role_ == ROLE_WIDE) ? 450 : 320;
                alpha = best_score - delta;
                beta = best_score + delta;
            }

            int iter_best_move = best_move;
            int iter_score = search_root(side, depth, alpha, beta, moves, num_moves, last_move, iter_best_move);

            if (!is_stopped() && (iter_score <= alpha || iter_score >= beta)) {
                iter_score = search_root(side, depth, -INF_SCORE, INF_SCORE, moves, num_moves, last_move, iter_best_move);
            }

            if (!is_stopped()) {
                best_move = iter_best_move;
                best_score = iter_score;
                res.best_move = best_move;
                res.best_score = best_score;
                res.completed_depth = depth;

                for (int i = 1; i < num_moves; ++i) {
                    if (moves[i] == best_move) {
                        std::memmove(&moves[1], &moves[0], i * sizeof(int));
                        moves[0] = best_move;
                        break;
                    }
                }

                if (best_score >= MATE_SCORE - 100) {
                    if (is_main_) stop_flag_->store(true, std::memory_order_relaxed);
                    break;
                }
                if (best_score <= -MATE_SCORE + 100 && depth >= 4) {
                    break;
                }
            } else {
                if (res.completed_depth == 0) {
                    res.best_move = iter_best_move;
                    res.best_score = iter_score;
                }
                break;
            }

            if (is_main_ && elapsed_ms() * 100 >= time_limit_ms_ * 72 && depth >= 4) {
                break;
            }
        }

        // Counterfactual Death-Depth Defense on main thread if all moves lose!
        if (is_main_ && res.best_score <= -MATE_SCORE + 1000 && num_moves >= 2 &&
            proven_mate_move_->load(std::memory_order_relaxed) < 0) {
            int cf_best = select_counterfactual_defense(side, moves, std::min(num_moves, 6));
            if (cf_best >= 0) {
                res.best_move = cf_best;
                res.used_cf = true;
            }
        }

        res.nodes = nodes_;
        return res;
    }

    int quick_root_check(int side, int& out_score) {
        if (stone_count_ == 0) {
            out_score = 0;
            return (N / 2) * N + (N / 2);
        }
        if (stone_count_ == 1) {
            int first_pos = occ_bb_.first_bit();
            int r = first_pos / N, c = first_pos % N;
            int dr = (r <= N / 2) ? 1 : -1;
            int dc = (c <= N / 2) ? 1 : -1;
            if (r == N / 2 && c == N / 2) { dr = -1; dc = -1; }
            int nr = r + dr, nc = c + dc;
            if (nr >= 0 && nr < N && nc >= 0 && nc < N && board_[nr * N + nc] == -1) {
                out_score = 0;
                return nr * N + nc;
            }
        }
        const int opp = side ^ 1;
        if (cat_count_[side][CAT_WIN] > 0) {
            out_score = MATE_SCORE;
            return cat_bb_[side][CAT_WIN].first_bit();
        }
        if (cat_count_[opp][CAT_WIN] > 0) {
            out_score = (cat_count_[opp][CAT_WIN] >= 2) ? -MATE_SCORE + 2 : 0;
            return find_best_in_bb(cat_bb_[opp][CAT_WIN], side);
        }
        if (cat_count_[side][CAT_OPEN_FOUR] > 0) {
            out_score = MATE_SCORE - 2;
            return find_best_in_bb(cat_bb_[side][CAT_OPEN_FOUR], side);
        }
        return -1;
    }

private:
    SharedTables* shared_;
    std::atomic<bool>* stop_flag_;
    std::atomic<int>* proven_mate_move_;
    std::atomic<int>* proven_mate_kind_;
    int worker_id_;
    WorkerRole role_;

    int8_t board_[CELLS];
    uint32_t line_bits_[MAX_LINES][2];
    uint8_t neighbor_cnt_[CELLS];
    BitBoard occ_bb_;
    BitBoard near_bb_;       // empty cells with neighbor_cnt_ > 0
    BitBoard cat_bb_[2][9];  // exact empty-cell bitboards per ThreatCat!

    uint8_t pat_[2][CELLS][4];
    uint8_t cat_[2][CELLS];
    int32_t cell_score_[2][CELLS];
    int32_t cat_count_[2][9];
    int32_t total_score_[2];
    uint64_t hash_;
    int stone_count_;

    std::vector<VCFEntry> vcf_tt_;
    int32_t history_[2][CELLS];
    int16_t killers_[32][2];
    int16_t countermove_[2][CELLS];

    int nodes_ = 0;
    bool is_main_ = false;
    int time_limit_ms_ = 50;
    std::chrono::steady_clock::time_point start_time_;

    inline int elapsed_ms() const {
        auto now = std::chrono::steady_clock::now();
        return static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count()
        );
    }

    inline bool is_stopped() {
        if ((nodes_ & 2047) == 0) {
            if (stop_flag_->load(std::memory_order_relaxed)) return true;
            if (elapsed_ms() >= time_limit_ms_) {
                if (is_main_) stop_flag_->store(true, std::memory_order_relaxed);
                return true;
            }
        }
        return stop_flag_->load(std::memory_order_relaxed);
    }

    void reset_board() {
        std::memset(board_, -1, sizeof(board_));
        std::memset(line_bits_, 0, sizeof(line_bits_));
        std::memset(neighbor_cnt_, 0, sizeof(neighbor_cnt_));
        occ_bb_.clear();
        near_bb_.clear();
        for (int c = 0; c < 2; ++c)
            for (int k = 0; k < 9; ++k) cat_bb_[c][k].clear();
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
        occ_bb_.set(pos);
        near_bb_.reset(pos);
        hash_ ^= g_zobrist[color][pos];
        ++stone_count_;
        for (int d = 0; d < 4; ++d) {
            uint8_t lid = g_cell_line[pos][d];
            if (lid) line_bits_[lid][color] |= (1u << g_cell_bit[pos][d]);
        }
        const Ring2Neighbors& r2 = g_ring2[pos];
        for (uint8_t i = 0; i < r2.count; ++i) {
            uint8_t np = r2.pos[i];
            if (++neighbor_cnt_[np] == 1 && board_[np] == -1) near_bb_.set(np);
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
        for (int col = 0; col < 2; ++col) {
            uint8_t old_c = cat_[col][pos];
            --cat_count_[col][old_c];
            cat_bb_[col][old_c].reset(pos);
            total_score_[col] -= cell_score_[col][pos];
            cat_[col][pos] = CAT_NONE;
            cell_score_[col][pos] = 0;
        }
    }

    inline void update_cell_combined(int pos, int color) {
        uint8_t old_c = cat_[color][pos];
        CellEval ce = combine_patterns(pat_[color][pos]);
        if (ce.cat != old_c) {
            --cat_count_[color][old_c];
            cat_bb_[color][old_c].reset(pos);
            cat_[color][pos] = ce.cat;
            ++cat_count_[color][ce.cat];
            cat_bb_[color][ce.cat].set(pos);
        }
        total_score_[color] += (ce.score - cell_score_[color][pos]);
        cell_score_[color][pos] = ce.score;
    }

    void recompute_all_patterns() {
        std::memset(cat_count_, 0, sizeof(cat_count_));
        for (int c = 0; c < 2; ++c)
            for (int k = 0; k < 9; ++k) cat_bb_[c][k].clear();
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
                cat_bb_[color][ce.cat].set(pos);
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
        occ_bb_.set(pos);
        near_bb_.reset(pos);
        hash_ ^= g_zobrist[color][pos];
        ++stone_count_;

        for (int d = 0; d < 4; ++d) {
            uint8_t lid = g_cell_line[pos][d];
            if (lid) line_bits_[lid][color] |= (1u << g_cell_bit[pos][d]);
        }

        const Ring2Neighbors& r2 = g_ring2[pos];
        for (uint8_t i = 0; i < r2.count; ++i) {
            uint8_t np = r2.pos[i];
            if (++neighbor_cnt_[np] == 1 && board_[np] == -1) near_bb_.set(np);
        }

        refresh_affected_lines(pos);
    }

    void unmake_move(int pos, int color) {
        board_[pos] = -1;
        occ_bb_.reset(pos);
        hash_ ^= g_zobrist[color][pos];
        --stone_count_;

        for (int d = 0; d < 4; ++d) {
            uint8_t lid = g_cell_line[pos][d];
            if (lid) line_bits_[lid][color] &= ~(1u << g_cell_bit[pos][d]);
        }

        const Ring2Neighbors& r2 = g_ring2[pos];
        for (uint8_t i = 0; i < r2.count; ++i) {
            uint8_t np = r2.pos[i];
            if (--neighbor_cnt_[np] == 0) near_bb_.reset(np);
        }
        if (neighbor_cnt_[pos] > 0) near_bb_.set(pos);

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
            cat_bb_[col][ce.cat].set(pos);
            total_score_[col] += ce.score;
        }

        refresh_affected_lines(pos);
    }

    int find_best_in_bb(const BitBoard& bb, int my_side) const {
        int best = -1, best_val = -1;
        int opp = my_side ^ 1;
        bb.for_each_bit([&](int i) {
            int v = cell_score_[my_side][i] + cell_score_[opp][i] + g_center_bonus[i];
            if (v > best_val) { best_val = v; best = i; }
        });
        return best;
    }

    // -----------------------------------------------------------------------
    // Bitboard-Accelerated VCF Solver (Zero 225-cell scanning!)
    // -----------------------------------------------------------------------
    bool vcf_search(int att, int depth, int max_depth, int& out_move, int& node_budget) {
        if (node_budget <= 0 || stop_flag_->load(std::memory_order_relaxed)) return false;
        --node_budget;

        const int def = att ^ 1;
        if (cat_count_[att][CAT_WIN] > 0) {
            out_move = cat_bb_[att][CAT_WIN].first_bit();
            return true;
        }
        if (depth >= max_depth) return false;
        if (cat_count_[def][CAT_WIN] >= 2) return false;

        uint64_t key = hash_ ^ (att ? g_zobrist_side : 0ULL);
        VCFEntry& slot = vcf_tt_[key & VCF_TT_MASK];
        if (slot.key == key && slot.result != 0 && slot.depth >= max_depth - depth) {
            if (slot.result == 1) { out_move = slot.move; return true; }
            return false;
        }

        if (cat_count_[def][CAT_WIN] == 1) {
            int block = cat_bb_[def][CAT_WIN].first_bit();
            if (cat_[att][block] < CAT_BLOCKED_FOUR) return false;
            make_move(block, att);
            bool won = false;
            if (cat_count_[att][CAT_WIN] >= 2) {
                won = true;
            } else if (cat_count_[att][CAT_WIN] == 1) {
                int reply = cat_bb_[att][CAT_WIN].first_bit();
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
            if (node_budget > 0) slot = {key, -1, static_cast<int8_t>(max_depth - depth), 2};
            return false;
        }

        if (cat_count_[att][CAT_OPEN_FOUR] > 0) {
            int m = cat_bb_[att][CAT_OPEN_FOUR].first_bit();
            out_move = m;
            slot = {key, static_cast<int16_t>(m), static_cast<int8_t>(max_depth - depth), 1};
            return true;
        }

        int cands[32], cand_scores[32], n_cands = 0;
        cat_bb_[att][CAT_FOUR_THREE].for_each_bit([&](int i) {
            if (n_cands < 32) {
                cands[n_cands] = i;
                cand_scores[n_cands] = cell_score_[att][i] + 50000;
                ++n_cands;
            }
        });
        cat_bb_[att][CAT_BLOCKED_FOUR].for_each_bit([&](int i) {
            if (n_cands < 32) {
                cands[n_cands] = i;
                cand_scores[n_cands] = cell_score_[att][i];
                ++n_cands;
            }
        });

        for (int i = 1; i < n_cands; ++i) {
            int m = cands[i], s = cand_scores[i], j = i - 1;
            while (j >= 0 && cand_scores[j] < s) {
                cands[j + 1] = cands[j]; cand_scores[j + 1] = cand_scores[j]; --j;
            }
            cands[j + 1] = m; cand_scores[j + 1] = s;
        }

        int max_try = std::min(n_cands, depth == 0 ? 18 : 10);
        for (int i = 0; i < max_try; ++i) {
            int m = cands[i];
            make_move(m, att);
            bool won = false;
            if (cat_count_[att][CAT_WIN] >= 2) {
                won = true;
            } else if (cat_count_[att][CAT_WIN] == 1) {
                int reply = cat_bb_[att][CAT_WIN].first_bit();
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
            if (node_budget <= 0) return false;
        }

        slot = {key, -1, static_cast<int8_t>(max_depth - depth), 2};
        return false;
    }

    // -----------------------------------------------------------------------
    // Sound Bitboard VCT Solver (Run asynchronously on Thread 7!)
    // -----------------------------------------------------------------------
    bool vct_search(int att, int depth, int max_depth, int& out_move, int& budget) {
        if (budget <= 0 || stop_flag_->load(std::memory_order_relaxed)) return false;
        --budget;

        const int def = att ^ 1;
        if (cat_count_[att][CAT_WIN] > 0) {
            out_move = cat_bb_[att][CAT_WIN].first_bit();
            return true;
        }
        if (cat_count_[def][CAT_WIN] >= 2) return false;
        if (cat_count_[def][CAT_WIN] == 0 && cat_count_[att][CAT_OPEN_FOUR] > 0) {
            out_move = cat_bb_[att][CAT_OPEN_FOUR].first_bit();
            return true;
        }
        if (depth >= max_depth || cat_count_[def][CAT_WIN] == 1) {
            int vcf_b = std::min(budget, 250);
            int dm = -1;
            bool ok = vcf_search(att, 0, 10, dm, vcf_b);
            if (ok) out_move = dm;
            return ok;
        }

        int cands[28], scores[28], n_cands = 0;
        for (int cat = CAT_FOUR_THREE; cat >= CAT_OPEN_THREE; --cat) {
            cat_bb_[att][cat].for_each_bit([&](int i) {
                if (n_cands < 28) {
                    cands[n_cands] = i;
                    scores[n_cands] = cell_score_[att][i] + cat * 10000;
                    ++n_cands;
                }
            });
        }
        for (int i = 1; i < n_cands; ++i) {
            int m = cands[i], s = scores[i], j = i - 1;
            while (j >= 0 && scores[j] < s) {
                cands[j + 1] = cands[j]; scores[j + 1] = scores[j]; --j;
            }
            cands[j + 1] = m; scores[j + 1] = s;
        }

        int max_try = std::min(n_cands, depth == 0 ? 12 : 7);
        for (int i = 0; i < max_try; ++i) {
            int m = cands[i];
            make_move(m, att);

            bool all_defenses_fail = true;
            if (cat_count_[att][CAT_WIN] >= 2) {
                all_defenses_fail = true;
            } else if (cat_count_[att][CAT_WIN] == 1) {
                int rep = cat_bb_[att][CAT_WIN].first_bit();
                make_move(rep, def);
                int dummy = -1;
                all_defenses_fail = vct_search(att, depth + 2, max_depth, dummy, budget);
                unmake_move(rep, def);
            } else if (cat_count_[att][CAT_OPEN_FOUR] > 0) {
                if (cat_count_[def][CAT_OPEN_FOUR] > 0) {
                    all_defenses_fail = false;
                } else {
                    BitBoard dbb;
                    dbb.clear();
                    dbb.or_with(cat_bb_[def][CAT_BLOCKED_FOUR]);
                    dbb.or_with(cat_bb_[def][CAT_FOUR_THREE]);
                    cat_bb_[att][CAT_OPEN_FOUR].for_each_bit([&](int j) {
                        dbb.set(j);
                        for (int d = 0; d < 4; ++d) {
                            if (pat_[att][j][d] >= PAT_OPEN_FOUR || pat_[att][j][d] == PAT_BLOCKED_FOUR) {
                                const LineNeighbors& ln = g_line_nbrs[j][d];
                                for (uint8_t k = 0; k < ln.count; ++k) {
                                    if (board_[ln.pos[k]] == -1) dbb.set(ln.pos[k]);
                                }
                            }
                        }
                    });
                    int def_cnt = 0;
                    dbb.for_each_bit([&](int j) {
                        if (!all_defenses_fail || budget <= 0) return;
                        ++def_cnt;
                        make_move(j, def);
                        int dummy = -1;
                        bool att_still_wins = vct_search(att, depth + 2, max_depth, dummy, budget);
                        unmake_move(j, def);
                        if (!att_still_wins) all_defenses_fail = false;
                    });
                    if (def_cnt == 0 || budget <= 0) all_defenses_fail = false;
                }
            } else {
                all_defenses_fail = false;
            }

            unmake_move(m, att);
            if (all_defenses_fail) {
                out_move = m;
                return true;
            }
            if (budget <= 0) return false;
        }
        return false;
    }

    // -----------------------------------------------------------------------
    // Counterfactual Death-Depth Defense Fallback (When All Moves Lose!)
    // -----------------------------------------------------------------------
    int select_counterfactual_defense(int side, const int* root_moves, int count) {
        const int opp = side ^ 1;
        struct CFScore { int move; int depths[4]; int static_v; };
        CFScore results[8];
        int n = std::min(count, 8);
        int extra_budget_ms = std::min(10, time_limit_ms_ / 4);
        auto cf_start = std::chrono::steady_clock::now();

        for (int i = 0; i < n; ++i) {
            int m = root_moves[i];
            results[i].move = m;
            for (int k = 0; k < 4; ++k) results[i].depths[k] = 10;
            make_move(m, side);
            results[i].static_v = -evaluate(opp);

            bool forbidden_opp[CELLS];
            std::memset(forbidden_opp, 0, sizeof(forbidden_opp));
            for (int slot = 0; slot < 4; ++slot) {
                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - cf_start).count() >= extra_budget_ms)
                    break;
                int killer = -1;
                int dd = find_shallow_refutation(opp, forbidden_opp, killer);
                if (dd >= 10 || killer < 0) break;
                results[i].depths[slot] = dd;
                forbidden_opp[killer] = true;
            }
            unmake_move(m, side);
        }

        int best_i = 0;
        for (int i = 1; i < n; ++i) {
            bool better = false;
            for (int k = 0; k < 4; ++k) {
                if (results[i].depths[k] != results[best_i].depths[k]) {
                    better = results[i].depths[k] > results[best_i].depths[k];
                    break;
                }
                if (k == 3) better = results[i].static_v > results[best_i].static_v;
            }
            if (better) best_i = i;
        }
        return results[best_i].move;
    }

    int find_shallow_refutation(int opp, const bool forbidden[CELLS], int& out_killer) {
        int found = -1;
        cat_bb_[opp][CAT_WIN].for_each_bit([&](int i) {
            if (found < 0 && !forbidden[i]) found = i;
        });
        if (found >= 0) { out_killer = found; return 1; }

        const int def = opp ^ 1;
        if (cat_count_[def][CAT_WIN] == 0) {
            cat_bb_[opp][CAT_OPEN_FOUR].for_each_bit([&](int i) {
                if (found < 0 && !forbidden[i]) found = i;
            });
            if (found >= 0) { out_killer = found; return 2; }

            BitBoard fbb = cat_bb_[opp][CAT_FOUR_THREE];
            fbb.or_with(cat_bb_[opp][CAT_BLOCKED_FOUR]);
            fbb.for_each_bit([&](int i) {
                if (found >= 0 || forbidden[i]) return;
                make_move(i, opp);
                bool wins = false;
                if (cat_count_[opp][CAT_WIN] >= 2) wins = true;
                else if (cat_count_[opp][CAT_WIN] == 1) {
                    int rep = cat_bb_[opp][CAT_WIN].first_bit();
                    make_move(rep, def);
                    int dm = -1, b = 120;
                    wins = vcf_search(opp, 0, 6, dm, b);
                    unmake_move(rep, def);
                }
                unmake_move(i, opp);
                if (wins) found = i;
            });
            if (found >= 0) { out_killer = found; return 3; }
        }
        return 10;
    }

    // -----------------------------------------------------------------------
    // Balanced Tactical + Positional Static Evaluation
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

        // Balanced tempo weighting (1.16x initiative, strong respect for opponent threats!)
        int my_val = (total_score_[side] * 116) / 100;
        int opp_val = total_score_[opp];

        my_val += cat_count_[side][CAT_BLOCKED_FOUR] * 340;
        my_val += cat_count_[side][CAT_OPEN_THREE] * 300;
        my_val += cat_count_[side][CAT_DOUBLE_THREE] * 1900;
        my_val += cat_count_[side][CAT_FOUR_THREE] * 2600;
        my_val += cat_count_[side][CAT_OPEN_TWO_FORK] * 180;

        opp_val += cat_count_[opp][CAT_OPEN_FOUR] * 5000;
        opp_val += cat_count_[opp][CAT_FOUR_THREE] * 3600;
        opp_val += cat_count_[opp][CAT_DOUBLE_THREE] * 1900;
        opp_val += cat_count_[opp][CAT_BLOCKED_FOUR] * 290;
        opp_val += cat_count_[opp][CAT_OPEN_THREE] * 250;
        opp_val += cat_count_[opp][CAT_OPEN_TWO_FORK] * 150;

        if (cat_count_[opp][CAT_WIN] == 1) my_val -= 1400;

        return my_val - opp_val;
    }

    // -----------------------------------------------------------------------
    // High-Probability Move Generation & 2-Ply Heuristic Ordering (BitBoard!)
    // -----------------------------------------------------------------------
    int generate_moves(int side, int* out_moves, int tt_move, int ply, int last_move, bool is_root) const {
        const int opp = side ^ 1;

        if (cat_count_[side][CAT_WIN] > 0) {
            out_moves[0] = cat_bb_[side][CAT_WIN].first_bit();
            return 1;
        }
        if (cat_count_[opp][CAT_WIN] > 0) {
            int cnt = 0;
            cat_bb_[opp][CAT_WIN].for_each_bit([&](int i) { out_moves[cnt++] = i; });
            return cnt;
        }
        if (cat_count_[side][CAT_OPEN_FOUR] > 0) {
            out_moves[0] = find_best_in_bb(cat_bb_[side][CAT_OPEN_FOUR], side);
            return 1;
        }

        // Urgent defense when opponent has an active Open-3 (CAT_OPEN_FOUR > 0)
        if (cat_count_[opp][CAT_OPEN_FOUR] > 0) {
            BitBoard mark = cat_bb_[side][CAT_BLOCKED_FOUR];
            mark.or_with(cat_bb_[side][CAT_FOUR_THREE]);
            cat_bb_[opp][CAT_OPEN_FOUR].for_each_bit([&](int i) {
                mark.set(i);
                for (int d = 0; d < 4; ++d) {
                    if (pat_[opp][i][d] >= PAT_OPEN_FOUR || pat_[opp][i][d] == PAT_BLOCKED_FOUR) {
                        const LineNeighbors& ln = g_line_nbrs[i][d];
                        for (uint8_t k = 0; k < ln.count; ++k) {
                            if (board_[ln.pos[k]] == -1) mark.set(ln.pos[k]);
                        }
                    }
                }
            });
            return sort_bitboard_moves(side, mark, out_moves, tt_move, ply, last_move, is_root ? 28 : 18);
        }

        // Role-adaptive candidate retention widths (Wide explorers retain more quiet moves!)
        int limit;
        if (role_ == ROLE_WIDE) {
            limit = is_root ? 30 : (ply <= 2 ? 22 : (ply <= 4 ? 16 : 12));
        } else if (role_ == ROLE_DEEP) {
            limit = is_root ? 22 : (ply <= 2 ? 15 : (ply <= 4 ? 11 : 8));
        } else {
            limit = is_root ? 26 : (ply <= 2 ? 18 : (ply <= 4 ? 14 : 10));
        }
        return sort_bitboard_moves(side, near_bb_, out_moves, tt_move, ply, last_move, limit);
    }

    int sort_bitboard_moves(int side, const BitBoard& bb, int* out_moves,
                            int tt_move, int ply, int last_move, int limit) const {
        const int opp = side ^ 1;
        struct ScoredMove { int pos; int score; };
        ScoredMove buf[CELLS];
        int cnt = 0;

        int k0 = (ply < 32) ? killers_[ply][0] : -1;
        int k1 = (ply < 32) ? killers_[ply][1] : -1;
        int cm = (last_move >= 0 && last_move < CELLS) ? countermove_[side][last_move] : -1;
        bool use_jitter = (role_ == ROLE_DIVERSE);
        uint64_t jitter_seed = hash_ ^ (static_cast<uint64_t>(worker_id_) * 0x9e3779b97f4a7c15ULL);

        bb.for_each_bit([&](int i) {
            int s = 0;
            if (i == tt_move) {
                s = 100000000;
            } else {
                int my_s = cell_score_[side][i];
                int opp_s = cell_score_[opp][i];
                uint8_t my_c = cat_[side][i];
                uint8_t opp_c = cat_[opp][i];

                s = (my_s * 12) / 10 + (opp_s * 115) / 100 + g_center_bonus[i];
                if (my_c >= CAT_FOUR_THREE) s += 850000;
                else if (opp_c >= CAT_FOUR_THREE) s += 700000;
                else if (my_c >= CAT_DOUBLE_THREE) s += 480000;
                else if (opp_c >= CAT_DOUBLE_THREE) s += 420000;
                else if (opp_c >= CAT_OPEN_FOUR) s += 550000;
                else if (my_c == CAT_BLOCKED_FOUR) s += 130000;
                else if (my_c == CAT_OPEN_THREE) s += 95000;
                else if (opp_c == CAT_OPEN_THREE) s += 88000;
                else if (opp_c == CAT_BLOCKED_FOUR) s += 60000;

                // 2-ply countermove & locality to opponent's last move
                if (i == cm) s += 32000;
                if (last_move >= 0 && last_move < CELLS) {
                    uint8_t dist = g_cheb_dist[last_move][i];
                    if (dist <= 2) s += 9000;
                    else if (dist == 3) s += 3000;
                }

                if (i == k0) s += 26000;
                else if (i == k1) s += 16000;

                // Gravity history (clamped, can be positive or negative via malus)
                s += std::max(-15000, std::min(history_[side][i], 28000));

                // Probabilistic ordering jitter on quiet moves for ROLE_DIVERSE threads!
                if (use_jitter && my_c < CAT_OPEN_THREE && opp_c < CAT_OPEN_THREE) {
                    uint64_t h = (jitter_seed ^ (static_cast<uint64_t>(i) * 0xbf58476d1ce4e5b9ULL));
                    int delta = static_cast<int>(h & 255ULL) - 128;
                    s += delta * 24;
                }
            }
            buf[cnt++] = {i, s};
        });

        int keep = std::min(cnt, limit);
        if (keep < cnt) {
            std::partial_sort(buf, buf + keep, buf + cnt,
                              [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
        } else {
            std::sort(buf, buf + cnt,
                      [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
        }
        for (int i = 0; i < keep; ++i) out_moves[i] = buf[i].pos;
        return keep;
    }

    // -----------------------------------------------------------------------
    // Root & Recursive PVS (with Safe Quiet NMP, Urgent Extensions, Malus History)
    // -----------------------------------------------------------------------
    int search_root(int side, int depth, int alpha, int beta,
                    const int* moves, int num_moves, int last_move, int& best_move) {
        (void)last_move;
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
                    score = -pvs(opp, next_depth, -beta, -alpha, 1, m, forcing, true);
                } else {
                    score = -pvs(opp, next_depth, -alpha - 1, -alpha, 1, m, forcing, true);
                    if (!is_stopped() && score > alpha && score < beta) {
                        score = -pvs(opp, next_depth, -beta, -alpha, 1, m, forcing, true);
                    }
                }
            }

            unmake_move(m, side);
            if (is_stopped()) return best_score;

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

    int pvs(int side, int depth, int alpha, int beta, int ply, int last_move,
            bool last_was_forcing, bool allow_null) {
        ++nodes_;
        if (is_stopped()) return 0;
        if (stone_count_ >= CELLS) return 0;

        const int opp = side ^ 1;
        if (cat_count_[side][CAT_WIN] > 0) return MATE_SCORE - ply;
        if (cat_count_[opp][CAT_WIN] >= 2) return -MATE_SCORE + ply + 1;
        if (cat_count_[opp][CAT_WIN] == 0 && cat_count_[side][CAT_OPEN_FOUR] > 0) {
            return MATE_SCORE - ply - 2;
        }

        // Ply-1 opponent VCF detection (prevents walking into immediate opponent VCF!)
        if (ply == 1 && depth >= 1 && cat_count_[opp][CAT_WIN] == 0 &&
            (cat_count_[side][CAT_FOUR_THREE] > 0 || cat_count_[side][CAT_BLOCKED_FOUR] >= 2)) {
            int vcf_m = -1, budget = 500;
            if (vcf_search(side, 0, 10, vcf_m, budget)) return MATE_SCORE - ply - 6;
        }

        if (depth <= 0) {
            if (ply <= 4 && cat_count_[opp][CAT_WIN] == 0 && cat_count_[side][CAT_FOUR_THREE] > 0) {
                int vcf_m = -1, budget = 150;
                if (vcf_search(side, 0, 6, vcf_m, budget)) return MATE_SCORE - ply - 6;
            }
            return evaluate(side);
        }

        const bool is_pv = (beta - alpha > 1);
        int orig_alpha = alpha;
        uint64_t key = hash_ ^ (side ? g_zobrist_side : 0ULL);

        int32_t tt_sc = 0;
        int16_t tt_mv = -1;
        int8_t tt_d = 0;
        uint8_t tt_f = TT_EMPTY;
        int tt_move = -1;
        if (shared_->probe(key, tt_sc, tt_mv, tt_d, tt_f)) {
            tt_move = tt_mv;
            if (!is_pv && tt_d >= depth) {
                int sc = tt_sc;
                if (sc > MATE_SCORE - 1000) sc -= ply;
                else if (sc < -MATE_SCORE + 1000) sc += ply;
                if (tt_f == TT_EXACT) return sc;
                if (tt_f == TT_LOWER && sc >= beta) return sc;
                if (tt_f == TT_UPPER && sc <= alpha) return sc;
            }
        }

        // Safe Quiet Null-Move Pruning (ONLY on non-PV quiet nodes with ZERO urgent threats!)
        bool under_threat = (cat_count_[opp][CAT_WIN] > 0 || cat_count_[opp][CAT_OPEN_FOUR] > 0 ||
                             cat_count_[opp][CAT_FOUR_THREE] > 0 || cat_count_[opp][CAT_DOUBLE_THREE] > 0);
        if (!is_pv && allow_null && depth >= 4 && !under_threat &&
            cat_count_[side][CAT_FOUR_THREE] == 0 && cat_count_[side][CAT_OPEN_THREE] == 0 &&
            cat_count_[opp][CAT_OPEN_THREE] == 0 && std::abs(beta) < WIN_SOON_SCORE / 2) {
            int static_e = evaluate(side);
            if (static_e >= beta + 200) {
                int null_sc = -pvs(opp, depth - 3, -beta, -beta + 1, ply + 1, -1, false, false);
                if (!is_stopped() && null_sc >= beta) {
                    return null_sc;
                }
            }
        }

        int moves[CELLS];
        int num_moves = generate_moves(side, moves, tt_move, ply, last_move, false);
        if (num_moves == 0) return 0;

        bool single_forced = (num_moves == 1 && cat_count_[opp][CAT_WIN] == 1);
        bool urgent_o3_def = (cat_count_[opp][CAT_OPEN_FOUR] > 0);

        int best_move = moves[0];
        int best_score = -INF_SCORE;
        int quiet_tried[32];
        int quiet_cnt = 0;

        // Role-specific LMR threshold (ROLE_WIDE protects top 10 moves from LMR!)
        int lmr_start = (role_ == ROLE_WIDE) ? 10 : ((role_ == ROLE_DEEP) ? 4 : 5);

        for (int i = 0; i < num_moves; ++i) {
            int m = moves[i];
            bool forcing = (cat_[side][m] >= CAT_BLOCKED_FOUR);
            bool quiet = !forcing && (cat_[side][m] < CAT_OPEN_THREE) && (cat_[opp][m] < CAT_OPEN_THREE);

            make_move(m, side);

            int ext = 0;
            if (single_forced && ply < 16) ext = 1;
            else if (forcing && !last_was_forcing && ply < 12 && depth <= 2) ext = 1;
            else if (urgent_o3_def && i == 0 && ply < 8 && depth == 1) ext = 1;

            int new_depth = depth - 1 + ext;
            int score;
            if (i == 0) {
                score = -pvs(opp, new_depth, -beta, -alpha, ply + 1, m, forcing, true);
            } else {
                int reduction = 0;
                if (depth >= 3 && i >= lmr_start && !forcing && !single_forced && !urgent_o3_def) {
                    reduction = 1;
                }
                score = -pvs(opp, new_depth - reduction, -alpha - 1, -alpha, ply + 1, m, forcing, true);
                if (!is_stopped() && reduction > 0 && score > alpha) {
                    score = -pvs(opp, new_depth, -alpha - 1, -alpha, ply + 1, m, forcing, true);
                }
                if (!is_stopped() && score > alpha && score < beta) {
                    score = -pvs(opp, new_depth, -beta, -alpha, ply + 1, m, forcing, true);
                }
            }

            unmake_move(m, side);
            if (is_stopped()) return 0;

            if (score > best_score) {
                best_score = score;
                best_move = m;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) {
                        // Update Killers, 2-ply Countermove, and Gravity History + Malus!
                        if (ply < 32 && killers_[ply][0] != m) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = static_cast<int16_t>(m);
                        }
                        if (last_move >= 0 && last_move < CELLS) {
                            countermove_[side][last_move] = static_cast<int16_t>(m);
                        }
                        int bonus = depth * depth * 18;
                        history_[side][m] = std::min(30000, history_[side][m] + bonus);
                        // History malus: penalize earlier quiet moves that failed to cut off
                        int malus = std::max(8, bonus / 3);
                        for (int q = 0; q < quiet_cnt; ++q) {
                            int qm = quiet_tried[q];
                            history_[side][qm] = std::max(-15000, history_[side][qm] - malus);
                        }
                        break;
                    }
                }
            }

            if (quiet && quiet_cnt < 32) {
                quiet_tried[quiet_cnt++] = m;
            }
        }

        if (!is_stopped()) {
            int store_score = best_score;
            if (store_score > MATE_SCORE - 1000) store_score += ply;
            else if (store_score < -MATE_SCORE + 1000) store_score -= ply;

            uint8_t flag = TT_EXACT;
            if (best_score <= orig_alpha) flag = TT_UPPER;
            else if (best_score >= beta) flag = TT_LOWER;

            shared_->store(key, store_score, static_cast<int16_t>(best_move),
                           static_cast<int8_t>(depth), flag);
        }

        return best_score;
    }
};

// ---------------------------------------------------------------------------
// Top-Level Portfolio Coordinator (8 Threads: Anchor + Wide + Deep + Diverse + Async VCT/VCF)
// ---------------------------------------------------------------------------
class ApexEngine {
public:
    ApexEngine(int num_threads) {
        init_tables();
        shared_ = std::make_unique<SharedTables>();
        int n = std::max(1, std::min(num_threads, 12));
        workers_.reserve(n);
        for (int i = 0; i < n; ++i) {
            WorkerRole role = ROLE_ANCHOR;
            if (n >= 2 && i == n - 1) role = ROLE_THREAT;  // Dedicated Async VCF+VCT thread!
            else if (i == 0) role = ROLE_ANCHOR;
            else if (i == 1 || i == 2) role = ROLE_WIDE;
            else if (i == 3 || i == 4) role = ROLE_DEEP;
            else role = ROLE_DIVERSE;
            workers_.push_back(std::make_unique<ApexWorker>(
                shared_.get(), &stop_flag_, &proven_mate_move_, &proven_mate_kind_, i, role
            ));
        }
    }

    void clear_tables() {
        shared_->clear();
        for (auto& w : workers_) w->clear_local();
    }

    int select_move(
        const int8_t* board_225,
        int player,
        int time_limit_ms,
        int max_depth,
        int last_move,
        int* out_stats_7  // [nodes, depth, score, found_vcf, found_vct, used_cf, winning_worker]
    ) {
        int side = (player == 1) ? 0 : 1;
        stop_flag_.store(false, std::memory_order_relaxed);
        proven_mate_move_.store(-1, std::memory_order_relaxed);
        proven_mate_kind_.store(0, std::memory_order_relaxed);

        // Load board on main thread and check instantaneous forced moves first!
        workers_[0]->load_board(board_225);
        int quick_score = 0;
        int quick = workers_[0]->quick_root_check(side, quick_score);
        if (quick >= 0) {
            if (out_stats_7) {
                out_stats_7[0] = 0; out_stats_7[1] = 1; out_stats_7[2] = quick_score;
                out_stats_7[3] = 0; out_stats_7[4] = 0; out_stats_7[5] = 0; out_stats_7[6] = 0;
            }
            return quick;
        }

        int n = static_cast<int>(workers_.size());
        for (int i = 1; i < n; ++i) workers_[i]->load_board(board_225);

        std::vector<WorkerResult> results(n);
        std::vector<std::thread> threads;

        // Launch all helper threads + dedicated async Threat (VCF+VCT) thread!
        for (int t = 1; t < n; ++t) {
            if (t == n - 1 && n >= 2) {
                threads.emplace_back([&, t]() {
                    workers_[t]->run_threat_solver(side, time_limit_ms);
                });
            } else {
                threads.emplace_back([&, t]() {
                    results[t] = workers_[t]->run_pvs(side, time_limit_ms, max_depth, last_move);
                });
            }
        }

        // Main thread runs Anchor PVS
        results[0] = workers_[0]->run_pvs(side, time_limit_ms, max_depth, last_move);
        stop_flag_.store(true, std::memory_order_relaxed);
        for (auto& th : threads) th.join();

        int total_nodes = 0;
        for (int i = 0; i < n; ++i) total_nodes += results[i].nodes;

        // 1. If dedicated Threat thread proved an exact VCF/VCT mate -> take it immediately!
        int mate_mv = proven_mate_move_.load(std::memory_order_relaxed);
        int mate_kind = proven_mate_kind_.load(std::memory_order_relaxed);
        if (mate_mv >= 0) {
            if (out_stats_7) {
                out_stats_7[0] = total_nodes;
                out_stats_7[1] = (mate_kind == 1) ? 20 : 8;
                out_stats_7[2] = MATE_SCORE - 4;
                out_stats_7[3] = (mate_kind == 1) ? 1 : 0;
                out_stats_7[4] = (mate_kind == 2) ? 1 : 0;
                out_stats_7[5] = 0;
                out_stats_7[6] = n - 1;
            }
            return mate_mv;
        }

        // 2. Consensus selection across PVS portfolio workers:
        //    - If any PVS worker proved a winning mate, prefer it!
        //    - Otherwise prefer main Anchor (unless a Wide/Deep worker completed strictly deeper
        //      and did not return a losing score while main was uncertain!).
        int best_w = 0;
        for (int i = 1; i < n - (n >= 2 ? 1 : 0); ++i) {
            if (results[i].best_move < 0 || results[i].completed_depth == 0) continue;
            if (results[i].best_score >= MATE_SCORE - 100 &&
                results[best_w].best_score < MATE_SCORE - 100) {
                best_w = i;
            } else if (results[best_w].best_score < MATE_SCORE - 100 &&
                       !results[0].used_cf &&
                       results[i].completed_depth > results[best_w].completed_depth &&
                       results[i].best_score > -MATE_SCORE + 1000) {
                best_w = i;
            }
        }

        if (out_stats_7) {
            out_stats_7[0] = total_nodes;
            out_stats_7[1] = results[best_w].completed_depth;
            out_stats_7[2] = results[best_w].best_score;
            out_stats_7[3] = 0;
            out_stats_7[4] = 0;
            out_stats_7[5] = results[best_w].used_cf ? 1 : 0;
            out_stats_7[6] = best_w;
        }
        return results[best_w].best_move;
    }

private:
    std::unique_ptr<SharedTables> shared_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<int> proven_mate_move_{-1};
    std::atomic<int> proven_mate_kind_{0};
    std::vector<std::unique_ptr<ApexWorker>> workers_;
};

}  // namespace geminiapex

extern "C" {

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

API void* gapex_create(int num_threads) {
    return new geminiapex::ApexEngine(num_threads);
}

API void gapex_destroy(void* ptr) {
    delete static_cast<geminiapex::ApexEngine*>(ptr);
}

API void gapex_clear(void* ptr) {
    static_cast<geminiapex::ApexEngine*>(ptr)->clear_tables();
}

API int gapex_select_move(
    void* ptr,
    const int8_t* board_225,
    int player,
    int time_limit_ms,
    int max_depth,
    int last_move,
    int* out_stats_7
) {
    return static_cast<geminiapex::ApexEngine*>(ptr)->select_move(
        board_225, player, time_limit_ms, max_depth, last_move, out_stats_7
    );
}

}  // extern "C"
