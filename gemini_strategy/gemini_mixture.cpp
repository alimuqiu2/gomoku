// GeminiMixture: Hybrid C++17 Freestyle 15x15 Gomoku Engine
// Combines the strongest mechanisms of BOTH strategies:
//   1. GeminiGomoku selective search: 32-bit line bitboards, 65536 exact 9-cell LUT,
//      Zobrist TT, PVS + LMR + killer/history heuristics + 16-ply VCF solver.
//   2. Main-project exact 109-pattern 6-cell visited-mask deduplicated line evaluator
//      (incremental O(4 lines) per move!) fused into Dual-Track Evaluation.
//   3. Main-project Counterfactual Death-Depth Priority fallback for losing positions
//      (finds the hardest-to-refute trap defense instead of passive delayed loss).
//   4. Sound bounded VCT-lite (Four + Open-Three threat search) at root.
//   5. Multi-PV root export (for Plan B GPU wide-layer arbitration).
//   6. Optional Lazy SMP multi-threaded shared-TT search (Plan C).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace geminimix {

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
// Global Precomputed Tables
// ---------------------------------------------------------------------------
static uint8_t g_pat_lut[65536];         // 9-cell empty-center threat LUT
static int32_t g_pat6_centi[4096];       // Exact 109-pattern 6-cell centi-score LUT
static uint8_t g_pat6_valuable[4096];    // min_valuable rule gate for 6-cell window
static uint64_t g_zobrist[2][CELLS];
static uint64_t g_zobrist_side;
static int g_center_bonus[CELLS];

static int g_num_lines = 1;
static uint8_t g_line_len[MAX_LINES];
static uint32_t g_wall_bits[MAX_LINES];
static uint8_t g_cell_line[CELLS][4];
static uint8_t g_cell_bit[CELLS][4];

struct LineNeighbors {
    uint8_t count;
    uint8_t pos[8];
    uint8_t bit[8];
};
static LineNeighbors g_line_nbrs[CELLS][4];

static std::once_flag g_init_flag;

// Authoritative 109-entry table from main project's patterns.py (centi-scores)
struct Pat6Entry {
    const char* pat;
    int32_t centi;
};

static constexpr Pat6Entry AUTHORITATIVE_109[] = {
    {"000011", 4}, {"000101", 4}, {"000110", 4}, {"000111", 300},
    {"000112", 2}, {"001001", 1}, {"001010", 4}, {"001011", 300},
    {"001012", 2}, {"001100", 4}, {"001101", 300}, {"001102", 4},
    {"001110", 300}, {"001111", 2000}, {"001112", 4}, {"010001", 1},
    {"010010", 1}, {"010011", 4}, {"010012", 1}, {"010100", 4},
    {"010101", 4}, {"010102", 4}, {"010110", 300}, {"010111", 400},
    {"010112", 4}, {"011000", 4}, {"011001", 4}, {"011002", 4},
    {"011010", 300}, {"011011", 400}, {"011012", 4}, {"011100", 300},
    {"011101", 400}, {"011102", 300}, {"011110", 2000}, {"011111", 100000},
    {"011112", 400}, {"100001", 1}, {"100010", 1}, {"100011", 4},
    {"100012", 1}, {"100100", 1}, {"100101", 4}, {"100102", 1},
    {"100110", 4}, {"100111", 300}, {"100112", 4}, {"101000", 4},
    {"101001", 4}, {"101002", 4}, {"101010", 4}, {"101011", 300},
    {"101012", 4}, {"101100", 300}, {"101101", 300}, {"101102", 300},
    {"101110", 400}, {"101111", 2000}, {"101112", 400}, {"110000", 4},
    {"110001", 4}, {"110002", 4}, {"110010", 4}, {"110011", 4},
    {"110012", 4}, {"110100", 300}, {"110101", 300}, {"110102", 300},
    {"110110", 400}, {"110111", 500}, {"110112", 400}, {"111000", 300},
    {"111001", 300}, {"111002", 300}, {"111010", 400}, {"111011", 500},
    {"111012", 400}, {"111100", 2000}, {"111101", 2000}, {"111102", 2000},
    {"111110", 100000}, {"111111", 100000}, {"111112", 100000}, {"200011", 4},
    {"200101", 4}, {"200110", 4}, {"200111", 300}, {"201001", 1},
    {"201010", 4}, {"201011", 300}, {"201100", 4}, {"201101", 300},
    {"201110", 300}, {"201111", 2000}, {"210001", 1}, {"210010", 1},
    {"210011", 4}, {"210100", 2}, {"210101", 4}, {"210110", 4},
    {"210111", 400}, {"211000", 2}, {"211001", 4}, {"211010", 4},
    {"211011", 400}, {"211100", 4}, {"211101", 400}, {"211110", 400},
    {"211111", 100000}
};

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
            if (w[s + k] == 2) { ok = false; break; }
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
    g_line_len[lid] = static_cast<uint8_t>(len);
    uint32_t valid_mask = ((1u << len) - 1u) << 4;
    g_wall_bits[lid] = ~valid_mask;
    for (int i = 0; i < len; ++i) {
        g_cell_line[coords[i]][d] = static_cast<uint8_t>(lid);
        g_cell_bit[coords[i]][d] = static_cast<uint8_t>(i + 4);
    }
}

static void init_tables_impl() {
    // 1. Build 9-cell threat LUT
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

    // 2. Build exact 6-cell 109-pattern LUT (indexed by (own6 << 6) | blk6)
    std::memset(g_pat6_centi, 0, sizeof(g_pat6_centi));
    std::memset(g_pat6_valuable, 0, sizeof(g_pat6_valuable));
    for (const auto& entry : AUTHORITATIVE_109) {
        int own6 = 0, blk6 = 0;
        for (int k = 0; k < 6; ++k) {
            if (entry.pat[k] == '1') own6 |= (1 << k);
            else if (entry.pat[k] == '2') blk6 |= (1 << k);
        }
        int idx = (own6 << 6) | blk6;
        g_pat6_centi[idx] = entry.centi;
        g_pat6_valuable[idx] = 1;
    }

    // 3. Build line geometry
    g_num_lines = 1;
    g_line_len[0] = 0;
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
}

static void init_tables() {
    std::call_once(g_init_flag, init_tables_impl);
}

// ---------------------------------------------------------------------------
// Exact Incremental Deduplicated 6-Cell Line Evaluator (Main Project getv1!)
// ---------------------------------------------------------------------------
static inline int32_t eval_line_dedup_exact(uint32_t own_bits, uint32_t blk_bits, int len) {
    // own_bits has stones in bits [4 .. 4+len-1].
    // blk_bits already includes wall bits (<4 and >=4+len) and opponent stones.
    uint32_t valid_own = (own_bits >> 4) & ((1u << len) - 1u);
    if (valid_own == 0) return 0;

    // Extract maximal runs: at most ceil(15/2) = 8 runs
    struct Run {
        int8_t start;
        int8_t length;
    };
    Run runs[8];
    int n_runs = 0;
    int pos = 0;
    while (pos < len) {
        if ((valid_own >> pos) & 1u) {
            int s = pos;
            while (pos < len && ((valid_own >> pos) & 1u)) ++pos;
            runs[n_runs++] = {static_cast<int8_t>(s), static_cast<int8_t>(pos - s)};
        } else {
            ++pos;
        }
    }

    // Sort by length descending, start ascending (tiny insertion sort, n_runs <= 8)
    for (int i = 1; i < n_runs; ++i) {
        Run key = runs[i];
        int j = i - 1;
        while (j >= 0 && (runs[j].length < key.length ||
                          (runs[j].length == key.length && runs[j].start > key.start))) {
            runs[j + 1] = runs[j];
            --j;
        }
        runs[j + 1] = key;
    }

    // Main project min_valuable priority reduction with visited bitmask!
    uint32_t visited = 0;
    int32_t total = 0;
    // Padded window positions: q in [0 .. len-4], corresponding to line start s = q - 1,
    // which in own_bits/blk_bits is bit position (s + 4) = q + 3!
    const int max_q = len - 4;  // valid q: 0 <= q <= len - 4 (note len >= 5 => max_q >= 1)

    for (int i = 0; i < n_runs; ++i) {
        int s = runs[i].start;
        int rlen = runs[i].length;
        uint32_t run_mask = ((1u << rlen) - 1u) << s;
        if ((run_mask & ~visited) == 0) continue;  // fully visited

        if (rlen >= 5) {
            total += 100000;
            visited |= run_mask;
            continue;
        }

        // Candidate 6-cell windows covering [s .. s+rlen-1]:
        // window start ws in [s + rlen - 6 .. s], with q = ws + 1 in [0 .. max_q]
        int ws_min = std::max(-1, s + rlen - 6);
        int ws_max = std::min(max_q - 1, s);

        int32_t best_val = 1000000000;
        int best_ws = -100;
        int leftmost_legal_ws = -100;

        for (int ws = ws_min; ws <= ws_max; ++ws) {
            int bit_shift = ws + 4;  // bit position in own_bits / blk_bits (>= 3)
            uint32_t o6 = (own_bits >> bit_shift) & 0x3Fu;
            uint32_t b6 = (blk_bits >> bit_shift) & 0x3Fu;
            // Legal iff internal 4 cells (bits 1..4) are not blocked
            if (b6 & 0x1Eu) continue;
            if (leftmost_legal_ws == -100) leftmost_legal_ws = ws;
            int idx = (o6 << 6) | b6;
            if (g_pat6_valuable[idx]) {
                int32_t sc = g_pat6_centi[idx];
                if (sc < best_val) {
                    best_val = sc;
                    best_ws = ws;
                }
            }
        }

        if (best_ws != -100) {
            total += best_val;
            // Mark only selected window's own stones inside [0..len-1]
            int bit_shift = best_ws + 4;
            uint32_t o6 = (own_bits >> bit_shift) & 0x3Fu;
            uint32_t marked = (best_ws >= 0) ? (o6 << best_ws) : (o6 >> (-best_ws));
            visited |= (marked & valid_own);
        } else if (leftmost_legal_ws != -100) {
            int bit_shift = leftmost_legal_ws + 4;
            uint32_t o6 = (own_bits >> bit_shift) & 0x3Fu;
            uint32_t marked = (leftmost_legal_ws >= 0)
                                  ? (o6 << leftmost_legal_ws)
                                  : (o6 >> (-leftmost_legal_ws));
            visited |= (marked & valid_own);
        } else {
            visited |= run_mask;
        }
    }
    return total;
}

static constexpr int PAT_SCORE[11] = {
    0, 3, 14, 55, 110, 95, 520, 640, 720, 4200, 50000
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
// Lock-Free Shared Transposition Table (Safe for Lazy SMP!)
// ---------------------------------------------------------------------------
enum TTFlag : uint8_t {
    TT_EMPTY = 0,
    TT_EXACT = 1,
    TT_LOWER = 2,
    TT_UPPER = 3
};

// Packed 64-bit payload + 64-bit XOR-verified key for lock-free Lazy SMP safety
struct SharedTTEntry {
    std::atomic<uint64_t> key_xor;
    std::atomic<uint64_t> data;
};

static inline uint64_t pack_tt_data(int32_t score, int16_t best_move, int8_t depth, uint8_t flag) {
    uint64_t d = static_cast<uint32_t>(score);
    d |= (static_cast<uint64_t>(static_cast<uint16_t>(best_move)) << 32);
    d |= (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 48);
    d |= (static_cast<uint64_t>(flag) << 56);
    return d;
}

static inline void unpack_tt_data(uint64_t d, int32_t& score, int16_t& best_move, int8_t& depth, uint8_t& flag) {
    score = static_cast<int32_t>(d & 0xFFFFFFFFULL);
    best_move = static_cast<int16_t>((d >> 32) & 0xFFFFULL);
    depth = static_cast<int8_t>((d >> 48) & 0xFFULL);
    flag = static_cast<uint8_t>((d >> 56) & 0xFFULL);
}

struct VCFEntry {
    uint64_t key;
    int16_t move;
    int8_t depth;
    uint8_t result; // 0=empty, 1=win, 2=fail
};

static constexpr int TT_BITS = 21;  // 2M entries (~32 MB)
static constexpr int TT_SIZE = 1 << TT_BITS;
static constexpr int TT_MASK = TT_SIZE - 1;

static constexpr int VCF_TT_BITS = 18;
static constexpr int VCF_TT_SIZE = 1 << VCF_TT_BITS;
static constexpr int VCF_TT_MASK = VCF_TT_SIZE - 1;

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
        unpack_tt_data(d, score, move, depth, flag);
        return flag != TT_EMPTY;
    }
    inline void store(uint64_t key, int32_t score, int16_t move, int8_t depth, uint8_t flag) {
        SharedTTEntry& e = tt[key & TT_MASK];
        uint64_t old_d = e.data.load(std::memory_order_relaxed);
        uint64_t old_kx = e.key_xor.load(std::memory_order_relaxed);
        if ((old_kx ^ old_d) == key) {
            int8_t old_depth = static_cast<int8_t>((old_d >> 48) & 0xFFULL);
            if (old_depth > depth) return;
        }
        uint64_t d = pack_tt_data(score, move, depth, flag);
        e.data.store(d, std::memory_order_relaxed);
        e.key_xor.store(key ^ d, std::memory_order_relaxed);
    }
};

// ---------------------------------------------------------------------------
// Mixture Configuration Flags (for clean ablations!)
// ---------------------------------------------------------------------------
struct MixConfig {
    int dedup_weight_pct = 80;     // Weight of exact PatternNet dedup line score (0 = disabled)
    bool enable_vct = true;        // Root bounded VCT-lite (fours + open-threes)
    bool enable_cf_defense = true; // Counterfactual death-depth fallback when losing
    bool regime_gating = true;     // Dynamic dedup/tactical balance by board regime
    int num_threads = 1;           // 1 = single-thread (Plan A), 4 = Lazy SMP (Plan C)
};

// ---------------------------------------------------------------------------
// Per-Thread Search Worker
// ---------------------------------------------------------------------------
class Worker {
public:
    Worker(SharedTables* shared, const MixConfig& cfg, std::atomic<bool>* stop_flag)
        : shared_(shared), cfg_(cfg), stop_flag_(stop_flag), vcf_tt_(VCF_TT_SIZE) {
        clear_local();
        reset_board();
    }

    void clear_local() {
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

    // Exported helper for unit-testing exact PatternNet dedup line score parity!
    void get_dedup_scores(int32_t& black_out, int32_t& white_out) const {
        black_out = std::min(100000, dedup_total_[0]);
        white_out = std::min(100000, dedup_total_[1]);
    }

    // Search and fill up to `max_pv` top moves and scores (sorted descending).
    int search_multipv(
        int side,
        int time_limit_ms,
        int max_depth_limit,
        int max_pv,
        int* out_moves,
        int* out_scores,
        int worker_id,
        bool is_main_thread
    ) {
        nodes_ = 0;
        vcf_nodes_ = 0;
        depth_reached_ = 0;
        found_vcf_ = false;
        found_vct_ = false;
        used_cf_defense_ = false;
        start_time_ = std::chrono::steady_clock::now();
        time_limit_ms_ = std::max(1, time_limit_ms);
        is_main_ = is_main_thread;
        worker_id_ = worker_id;

        if (stone_count_ == 0) {
            out_moves[0] = (N / 2) * N + (N / 2);
            out_scores[0] = 0;
            depth_reached_ = 1;
            return 1;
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
                out_moves[0] = nr * N + nc;
                out_scores[0] = 0;
                depth_reached_ = 1;
                return 1;
            }
        }

        const int opp = side ^ 1;

        // 1. Immediate WIN
        if (cat_count_[side][CAT_WIN] > 0) {
            out_moves[0] = find_first_cat(side, CAT_WIN);
            out_scores[0] = MATE_SCORE;
            depth_reached_ = 1;
            return 1;
        }

        // 2. Forced block of opponent immediate WIN
        if (cat_count_[opp][CAT_WIN] > 0) {
            out_moves[0] = find_best_cat(opp, CAT_WIN, side);
            out_scores[0] = (cat_count_[opp][CAT_WIN] >= 2) ? -MATE_SCORE + 2 : 0;
            depth_reached_ = 1;
            return 1;
        }

        // 3. Unstoppable OPEN_FOUR / 4-4
        if (cat_count_[side][CAT_OPEN_FOUR] > 0) {
            out_moves[0] = find_best_cat(side, CAT_OPEN_FOUR, side);
            out_scores[0] = MATE_SCORE - 2;
            depth_reached_ = 2;
            return 1;
        }

        // 4. Root VCF Solver (up to 16-ply forced four-mate)
        if (is_main_) {
            int vcf_move = -1;
            int vcf_budget = 25000;
            if (vcf_search(side, 0, 16, vcf_move, vcf_budget) && vcf_move >= 0) {
                found_vcf_ = true;
                depth_reached_ = 16;
                out_moves[0] = vcf_move;
                out_scores[0] = MATE_SCORE - 4;
                return 1;
            }
        }

        // 5. Sound Bounded Root VCT-lite (fours + open-threes, up to 6 plies, tight budget)
        if (is_main_ && cfg_.enable_vct && cat_count_[opp][CAT_OPEN_FOUR] == 0 &&
            (cat_count_[side][CAT_OPEN_THREE] > 0 || cat_count_[side][CAT_DOUBLE_THREE] > 0 ||
             cat_count_[side][CAT_FOUR_THREE] > 0 || cat_count_[side][CAT_BLOCKED_FOUR] > 0)) {
            int vct_move = -1;
            int vct_budget = 2500;
            if (vct_search(side, 0, 6, vct_move, vct_budget) && vct_move >= 0) {
                found_vct_ = true;
                depth_reached_ = 8;
                out_moves[0] = vct_move;
                out_scores[0] = MATE_SCORE - 8;
                return 1;
            }
        }

        // 6. Generate root candidates
        int moves[CELLS];
        int num_moves = generate_moves(side, moves, -1, 0, true);
        if (num_moves == 0) {
            for (int i = 0; i < CELLS; ++i) {
                if (board_[i] == -1) { out_moves[0] = i; out_scores[0] = 0; return 1; }
            }
            return 0;
        }
        if (num_moves == 1) {
            out_moves[0] = moves[0];
            out_scores[0] = 0;
            depth_reached_ = 1;
            return 1;
        }

        // Decay history & clear killers
        for (int c = 0; c < 2; ++c) {
            for (int i = 0; i < CELLS; ++i) history_[c][i] >>= 2;
        }
        std::memset(killers_, -1, sizeof(killers_));

        // Slight move order diversification for helper threads in Lazy SMP
        if (worker_id_ > 0 && num_moves >= 4) {
            int swap_idx = 1 + (worker_id_ % std::min(5, num_moves - 1));
            std::swap(moves[0], moves[swap_idx]);
        }

        int root_scores[CELLS];
        for (int i = 0; i < num_moves; ++i) root_scores[i] = -INF_SCORE;
        int best_move = moves[0];
        int best_score = 0;
        int max_d = std::max(1, std::min(max_depth_limit, 14));
        int want_pv = std::max(1, std::min(max_pv, num_moves));

        int start_d = (worker_id_ > 0) ? (1 + (worker_id_ % 2)) : 1;

        for (int depth = start_d; depth <= max_d; ++depth) {
            if (is_stopped()) break;

            int iter_scores[CELLS];
            for (int i = 0; i < num_moves; ++i) iter_scores[i] = -INF_SCORE;

            if (want_pv == 1) {
                int alpha = -INF_SCORE;
                int beta = INF_SCORE;
                if (depth >= 4 && std::abs(best_score) < WIN_SOON_SCORE / 2) {
                    alpha = best_score - 350;
                    beta = best_score + 350;
                }
                int iter_best_move = best_move;
                int iter_score = search_root(side, depth, alpha, beta, moves, num_moves, iter_best_move, iter_scores);
                if (!is_stopped() && (iter_score <= alpha || iter_score >= beta)) {
                    iter_score = search_root(side, depth, -INF_SCORE, INF_SCORE, moves, num_moves, iter_best_move, iter_scores);
                }
                if (!is_stopped()) {
                    best_move = iter_best_move;
                    best_score = iter_score;
                    depth_reached_ = depth;
                    std::memcpy(root_scores, iter_scores, num_moves * sizeof(int));
                    // Move best to front
                    for (int i = 1; i < num_moves; ++i) {
                        if (moves[i] == best_move) {
                            std::memmove(&moves[1], &moves[0], i * sizeof(int));
                            std::memmove(&root_scores[1], &root_scores[0], i * sizeof(int));
                            moves[0] = best_move;
                            root_scores[0] = best_score;
                            break;
                        }
                    }
                    if (best_score >= MATE_SCORE - 100 || best_score <= -MATE_SCORE + 100) break;
                } else {
                    if (depth == start_d) best_move = iter_best_move;
                    break;
                }
            } else {
                // Multi-PV root search: score top `want_pv` accurately
                int iter_best_move = best_move;
                search_root_multipv(side, depth, moves, num_moves, want_pv, iter_scores);
                if (!is_stopped()) {
                    // Sort moves by iter_scores descending
                    int order[CELLS];
                    for (int i = 0; i < num_moves; ++i) order[i] = i;
                    std::stable_sort(order, order + num_moves, [&](int a, int b) {
                        return iter_scores[a] > iter_scores[b];
                    });
                    int new_moves[CELLS];
                    for (int i = 0; i < num_moves; ++i) {
                        new_moves[i] = moves[order[i]];
                        root_scores[i] = iter_scores[order[i]];
                    }
                    std::memcpy(moves, new_moves, num_moves * sizeof(int));
                    best_move = moves[0];
                    best_score = root_scores[0];
                    depth_reached_ = depth;
                    if (best_score >= MATE_SCORE - 100 || best_score <= -MATE_SCORE + 100) break;
                } else {
                    if (depth == start_d) best_move = iter_best_move;
                    break;
                }
            }

            if (is_main_ && elapsed_ms() * 100 >= time_limit_ms_ * 72 && depth >= 4) {
                break;
            }
        }

        // 7. Counterfactual Death-Depth Defense Fallback when ALL root moves lose!
        if (is_main_ && cfg_.enable_cf_defense && best_score <= -MATE_SCORE + 1000 && num_moves >= 2) {
            int cf_best = select_counterfactual_defense(side, moves, std::min(num_moves, 6));
            if (cf_best >= 0) {
                used_cf_defense_ = true;
                for (int i = 1; i < num_moves; ++i) {
                    if (moves[i] == cf_best) {
                        std::swap(moves[0], moves[i]);
                        std::swap(root_scores[0], root_scores[i]);
                        break;
                    }
                }
                best_move = moves[0];
            }
        }

        int out_n = std::min(want_pv, num_moves);
        for (int i = 0; i < out_n; ++i) {
            out_moves[i] = moves[i];
            out_scores[i] = (i == 0 && root_scores[0] == -INF_SCORE) ? best_score : root_scores[i];
        }
        return out_n;
    }

    int nodes() const { return nodes_; }
    int vcf_nodes() const { return vcf_nodes_; }
    int depth_reached() const { return depth_reached_; }
    bool found_vcf() const { return found_vcf_; }
    bool found_vct() const { return found_vct_; }
    bool used_cf_defense() const { return used_cf_defense_; }

private:
    SharedTables* shared_;
    MixConfig cfg_;
    std::atomic<bool>* stop_flag_;

    int8_t board_[CELLS];
    uint32_t line_bits_[MAX_LINES][2];
    int32_t line_dedup_[MAX_LINES][2];
    int32_t dedup_total_[2];

    uint8_t neighbor_cnt_[CELLS];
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

    int nodes_ = 0;
    int vcf_nodes_ = 0;
    int depth_reached_ = 0;
    bool found_vcf_ = false;
    bool found_vct_ = false;
    bool used_cf_defense_ = false;
    bool is_main_ = true;
    int worker_id_ = 0;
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
            if (is_main_ && elapsed_ms() >= time_limit_ms_) {
                stop_flag_->store(true, std::memory_order_relaxed);
                return true;
            }
        }
        return stop_flag_->load(std::memory_order_relaxed);
    }

    void reset_board() {
        std::memset(board_, -1, sizeof(board_));
        std::memset(line_bits_, 0, sizeof(line_bits_));
        std::memset(line_dedup_, 0, sizeof(line_dedup_));
        dedup_total_[0] = dedup_total_[1] = 0;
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
            for (int nc = c0; nc <= c1; ++nc) ++neighbor_cnt_[base + nc];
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

    inline void update_line_dedup(uint8_t lid) {
        if (lid == 0 || cfg_.dedup_weight_pct == 0) return;
        uint32_t o0 = line_bits_[lid][0];
        uint32_t o1 = line_bits_[lid][1];
        uint32_t w = g_wall_bits[lid];
        int len = g_line_len[lid];
        int32_t s0 = eval_line_dedup_exact(o0, o1 | w, len);
        int32_t s1 = eval_line_dedup_exact(o1, o0 | w, len);
        dedup_total_[0] += (s0 - line_dedup_[lid][0]);
        dedup_total_[1] += (s1 - line_dedup_[lid][1]);
        line_dedup_[lid][0] = s0;
        line_dedup_[lid][1] = s1;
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
        dedup_total_[0] = dedup_total_[1] = 0;
        std::memset(line_dedup_, 0, sizeof(line_dedup_));
        for (int lid = 1; lid < g_num_lines; ++lid) {
            update_line_dedup(static_cast<uint8_t>(lid));
        }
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
            update_line_dedup(lid);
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
            for (int nc = c0; nc <= c1; ++nc) ++neighbor_cnt_[base + nc];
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
            for (int nc = c0; nc <= c1; ++nc) --neighbor_cnt_[base + nc];
        }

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
        int best = -1, best_val = -1;
        int opp = my_side ^ 1;
        for (int i = 0; i < CELLS; ++i) {
            if (board_[i] == -1 && cat_[target_color][i] == target_cat) {
                int v = cell_score_[my_side][i] + cell_score_[opp][i] + g_center_bonus[i];
                if (v > best_val) { best_val = v; best = i; }
            }
        }
        return best;
    }

    // -----------------------------------------------------------------------
    // Dedicated 16-ply VCF Solver
    // -----------------------------------------------------------------------
    bool vcf_search(int att, int depth, int max_depth, int& out_move, int& node_budget) {
        if (node_budget <= 0 || stop_flag_->load(std::memory_order_relaxed)) return false;
        --node_budget;
        ++vcf_nodes_;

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
            if (slot.result == 1) { out_move = slot.move; return true; }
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
            if (node_budget > 0) slot = {key, -1, static_cast<int8_t>(max_depth - depth), 2};
            return false;
        }

        if (cat_count_[att][CAT_OPEN_FOUR] > 0) {
            int m = find_first_cat(att, CAT_OPEN_FOUR);
            out_move = m;
            slot = {key, static_cast<int16_t>(m), static_cast<int8_t>(max_depth - depth), 1};
            return true;
        }

        int cands[32], cand_scores[32], n_cands = 0;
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
            int m = cands[i], s = cand_scores[i], j = i - 1;
            while (j >= 0 && cand_scores[j] < s) {
                cands[j + 1] = cands[j]; cand_scores[j + 1] = cand_scores[j]; --j;
            }
            cands[j + 1] = m; cand_scores[j + 1] = s;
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
            if (node_budget <= 0) return false;
        }

        slot = {key, -1, static_cast<int8_t>(max_depth - depth), 2};
        return false;
    }

    // -----------------------------------------------------------------------
    // Sound Bounded VCT-lite (Continuous Fours + Open-Threes)
    // -----------------------------------------------------------------------
    bool vct_search(int att, int depth, int max_depth, int& out_move, int& budget) {
        if (budget <= 0 || stop_flag_->load(std::memory_order_relaxed)) return false;
        --budget;

        const int def = att ^ 1;
        if (cat_count_[att][CAT_WIN] > 0) {
            out_move = find_first_cat(att, CAT_WIN);
            return true;
        }
        if (cat_count_[def][CAT_WIN] >= 2) return false;
        if (cat_count_[def][CAT_WIN] == 0 && cat_count_[att][CAT_OPEN_FOUR] > 0) {
            out_move = find_first_cat(att, CAT_OPEN_FOUR);
            return true;
        }
        if (depth >= max_depth) {
            int vcf_b = std::min(budget, 150);
            int dm = -1;
            bool ok = vcf_search(att, 0, 8, dm, vcf_b);
            if (ok) out_move = dm;
            return ok;
        }
        if (cat_count_[def][CAT_WIN] == 1) {
            // Forced defense: fall back to VCF continuation
            int vcf_b = std::min(budget, 200);
            int dm = -1;
            bool ok = vcf_search(att, 0, 8, dm, vcf_b);
            if (ok) out_move = dm;
            return ok;
        }

        // Collect threat moves: FOUR_THREE, DOUBLE_THREE, BLOCKED_FOUR, OPEN_THREE
        int cands[24], scores[24], n_cands = 0;
        for (int i = 0; i < CELLS; ++i) {
            if (board_[i] != -1) continue;
            uint8_t c = cat_[att][i];
            if (c >= CAT_OPEN_THREE) {
                if (n_cands < 24) {
                    cands[n_cands] = i;
                    scores[n_cands] = cell_score_[att][i] + (c * 10000);
                    ++n_cands;
                }
            }
        }
        for (int i = 1; i < n_cands; ++i) {
            int m = cands[i], s = scores[i], j = i - 1;
            while (j >= 0 && scores[j] < s) {
                cands[j + 1] = cands[j]; scores[j + 1] = scores[j]; --j;
            }
            cands[j + 1] = m; scores[j + 1] = s;
        }

        int max_try = std::min(n_cands, depth == 0 ? 10 : 6);
        for (int i = 0; i < max_try; ++i) {
            int m = cands[i];
            make_move(m, att);

            bool all_defenses_fail = true;
            if (cat_count_[att][CAT_WIN] >= 2) {
                all_defenses_fail = true;
            } else if (cat_count_[att][CAT_WIN] == 1) {
                // Four: defender has unique forced reply
                int rep = find_first_cat(att, CAT_WIN);
                make_move(rep, def);
                int dummy = -1;
                all_defenses_fail = vct_search(att, depth + 2, max_depth, dummy, budget);
                unmake_move(rep, def);
            } else if (cat_count_[att][CAT_OPEN_FOUR] > 0) {
                // Attacker created an open-3 (or double-3):
                // Sound defensive set = ALL def counter-fours + ALL cells along att's OPEN_FOUR lines
                if (cat_count_[def][CAT_OPEN_FOUR] > 0) {
                    // Defender can counter with immediate OPEN_FOUR!
                    all_defenses_fail = false;
                } else {
                    bool dmark[CELLS];
                    std::memset(dmark, 0, sizeof(dmark));
                    for (int j = 0; j < CELLS; ++j) {
                        if (board_[j] != -1) continue;
                        if (cat_[def][j] >= CAT_BLOCKED_FOUR) dmark[j] = true;
                        if (cat_[att][j] >= CAT_OPEN_FOUR) {
                            dmark[j] = true;
                            for (int d = 0; d < 4; ++d) {
                                if (pat_[att][j][d] >= PAT_OPEN_FOUR || pat_[att][j][d] == PAT_BLOCKED_FOUR) {
                                    const LineNeighbors& ln = g_line_nbrs[j][d];
                                    for (uint8_t k = 0; k < ln.count; ++k) {
                                        if (board_[ln.pos[k]] == -1) dmark[ln.pos[k]] = true;
                                    }
                                }
                            }
                        }
                    }
                    int def_cnt = 0;
                    for (int j = 0; j < CELLS; ++j) {
                        if (!dmark[j]) continue;
                        ++def_cnt;
                        make_move(j, def);
                        int dummy = -1;
                        bool att_still_wins = vct_search(att, depth + 2, max_depth, dummy, budget);
                        unmake_move(j, def);
                        if (!att_still_wins) {
                            all_defenses_fail = false;
                            break;
                        }
                        if (budget <= 0) { all_defenses_fail = false; break; }
                    }
                    if (def_cnt == 0) all_defenses_fail = false;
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
    // Counterfactual Death-Depth Defense Fallback (Main Project's Signature!)
    // -----------------------------------------------------------------------
    int select_counterfactual_defense(int side, const int* root_moves, int count) {
        const int opp = side ^ 1;
        // For each losing root move, measure how many distinct opponent refutations
        // kill us at shallow depth (lock out opponent's best killer move, re-test!).
        struct CFScore {
            int move;
            int depths[4];
            int static_v;
        };
        CFScore results[8];
        int n = std::min(count, 8);
        int extra_budget_ms = std::min(12, time_limit_ms_ / 3);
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
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - cf_start).count() >= extra_budget_ms) {
                    break;
                }
                int killer = -1;
                int death_d = find_shallow_refutation(opp, forbidden_opp, killer);
                if (death_d >= 10 || killer < 0) {
                    // No more shallow refutation found!
                    break;
                }
                results[i].depths[slot] = death_d;
                forbidden_opp[killer] = true; // Lock out this refutation, probe next best!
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
        // Depth 1: immediate WIN for opp
        for (int i = 0; i < CELLS; ++i) {
            if (board_[i] == -1 && !forbidden[i] && cat_[opp][i] == CAT_WIN) {
                out_killer = i;
                return 1;
            }
        }
        // Depth 2: immediate OPEN_FOUR / 4-4 for opp (when defender has no WIN)
        const int def = opp ^ 1;
        if (cat_count_[def][CAT_WIN] == 0) {
            for (int i = 0; i < CELLS; ++i) {
                if (board_[i] == -1 && !forbidden[i] && cat_[opp][i] == CAT_OPEN_FOUR) {
                    out_killer = i;
                    return 2;
                }
            }
            // Depth 3: FOUR_THREE or short 6-ply VCF
            for (int i = 0; i < CELLS; ++i) {
                if (board_[i] == -1 && !forbidden[i] &&
                    (cat_[opp][i] == CAT_FOUR_THREE || cat_[opp][i] == CAT_BLOCKED_FOUR)) {
                    make_move(i, opp);
                    bool wins = false;
                    if (cat_count_[opp][CAT_WIN] >= 2) {
                        wins = true;
                    } else if (cat_count_[opp][CAT_WIN] == 1) {
                        int rep = find_first_cat(opp, CAT_WIN);
                        make_move(rep, def);
                        int dm = -1, b = 120;
                        wins = vcf_search(opp, 0, 6, dm, b);
                        unmake_move(rep, def);
                    }
                    unmake_move(i, opp);
                    if (wins) {
                        out_killer = i;
                        return 3;
                    }
                }
            }
        }
        return 10;
    }

    // -----------------------------------------------------------------------
    // Dual-Track Static Evaluation (Empty-Cell Threat + Deduplicated PatternNet!)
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

        // Track 1: Empty-cell threat potential (great for cross-direction synergy & tempo)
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

        int track1 = my_val - opp_val;

        if (cfg_.dedup_weight_pct == 0) return track1;

        // Track 2: Exact Main-Project Deduplicated 6-Cell PatternNet Line Score!
        // Prevents empty-cell double counting on quiet/positional boards.
        int my_dedup = std::min(100000, dedup_total_[side]);
        int opp_dedup = std::min(100000, dedup_total_[opp]);
        int track2 = ((my_dedup * 115) / 100) - opp_dedup;

        // Regime Gating: in quiet/positional regimes (no urgent open-3/four), give
        // deduplicated line evaluation extra weight; in tactical fights, favor Track 1!
        int w_pct = cfg_.dedup_weight_pct;
        if (cfg_.regime_gating) {
            bool tactical = (cat_count_[side][CAT_OPEN_THREE] + cat_count_[opp][CAT_OPEN_THREE] +
                             cat_count_[side][CAT_BLOCKED_FOUR] + cat_count_[opp][CAT_BLOCKED_FOUR]) > 0;
            w_pct = tactical ? (w_pct * 75) / 100 : (w_pct * 135) / 100;
        }
        return track1 + (track2 * w_pct) / 100;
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
                if (board_[i] == -1 && cat_[opp][i] == CAT_WIN) out_moves[cnt++] = i;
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
                                if (board_[ln.pos[k]] == -1) mark[ln.pos[k]] = true;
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
                              [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
        } else {
            std::sort(buf, buf + cnt,
                      [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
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
                          [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
        for (int i = 0; i < keep; ++i) out_moves[i] = buf[i].pos;
        return keep;
    }

    // -----------------------------------------------------------------------
    // Root PVS (Single-PV and Multi-PV) & Recursive PVS
    // -----------------------------------------------------------------------
    int search_root(int side, int depth, int alpha, int beta,
                    const int* moves, int num_moves, int& best_move, int* out_scores) {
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
                    if (!is_stopped() && score > alpha && score < beta) {
                        score = -pvs(opp, next_depth, -beta, -alpha, 1, forcing);
                    }
                }
            }

            unmake_move(m, side);
            if (is_stopped()) return best_score;

            out_scores[i] = score;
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

    void search_root_multipv(int side, int depth, const int* moves, int num_moves,
                             int want_pv, int* out_scores) {
        const int opp = side ^ 1;
        // Maintain the `want_pv`-th best score seen so far as dynamic alpha floor!
        int top_k_scores[16];
        int k_limit = std::min(want_pv, 16);
        int filled = 0;

        for (int i = 0; i < num_moves; ++i) {
            int m = moves[i];
            bool forcing = (cat_[side][m] >= CAT_BLOCKED_FOUR);
            make_move(m, side);

            int alpha = (filled < k_limit) ? -INF_SCORE : (top_k_scores[k_limit - 1] - 1);
            int score;
            if (stone_count_ >= CELLS) {
                score = 0;
            } else {
                int next_depth = depth - 1 + (forcing ? 1 : 0);
                if (filled < k_limit) {
                    score = -pvs(opp, next_depth, -INF_SCORE, INF_SCORE, 1, forcing);
                } else {
                    score = -pvs(opp, next_depth, -alpha - 1, -alpha, 1, forcing);
                    if (!is_stopped() && score > alpha) {
                        score = -pvs(opp, next_depth, -INF_SCORE, -alpha, 1, forcing);
                    }
                }
            }

            unmake_move(m, side);
            if (is_stopped()) return;

            out_scores[i] = score;
            // Insert into sorted descending top_k_scores
            if (filled < k_limit) {
                top_k_scores[filled++] = score;
                std::sort(top_k_scores, top_k_scores + filled, std::greater<int>());
            } else if (score > top_k_scores[k_limit - 1]) {
                top_k_scores[k_limit - 1] = score;
                std::sort(top_k_scores, top_k_scores + k_limit, std::greater<int>());
            }
        }
    }

    int pvs(int side, int depth, int alpha, int beta, int ply, bool last_was_forcing) {
        ++nodes_;
        if (is_stopped()) return 0;
        if (stone_count_ >= CELLS) return 0;

        const int opp = side ^ 1;
        if (cat_count_[side][CAT_WIN] > 0) return MATE_SCORE - ply;
        if (cat_count_[opp][CAT_WIN] >= 2) return -MATE_SCORE + ply + 1;
        if (cat_count_[opp][CAT_WIN] == 0 && cat_count_[side][CAT_OPEN_FOUR] > 0) {
            return MATE_SCORE - ply - 2;
        }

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

        int orig_alpha = alpha;
        uint64_t key = hash_ ^ (side ? g_zobrist_side : 0ULL);
        int32_t tt_sc = 0;
        int16_t tt_mv = -1;
        int8_t tt_d = 0;
        uint8_t tt_f = TT_EMPTY;
        int tt_move = -1;
        if (shared_->probe(key, tt_sc, tt_mv, tt_d, tt_f)) {
            tt_move = tt_mv;
            if (tt_d >= depth) {
                int sc = tt_sc;
                if (sc > MATE_SCORE - 1000) sc -= ply;
                else if (sc < -MATE_SCORE + 1000) sc += ply;
                if (tt_f == TT_EXACT) return sc;
                if (tt_f == TT_LOWER && sc >= beta) return sc;
                if (tt_f == TT_UPPER && sc <= alpha) return sc;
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
                if (!is_stopped() && reduction > 0 && score > alpha) {
                    score = -pvs(opp, new_depth, -alpha - 1, -alpha, ply + 1, forcing);
                }
                if (!is_stopped() && score > alpha && score < beta) {
                    score = -pvs(opp, new_depth, -beta, -alpha, ply + 1, forcing);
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
// Top-Level Mixture Engine (Supports 1-thread Plan A & Multi-thread Lazy SMP Plan C)
// ---------------------------------------------------------------------------
class MixtureEngine {
public:
    MixtureEngine(const MixConfig& cfg) : cfg_(cfg) {
        init_tables();
        shared_ = std::make_unique<SharedTables>();
        int n_threads = std::max(1, std::min(cfg_.num_threads, 8));
        workers_.reserve(n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers_.push_back(std::make_unique<Worker>(shared_.get(), cfg_, &stop_flag_));
        }
    }

    void clear_tables() {
        shared_->clear();
        for (auto& w : workers_) w->clear_local();
    }

    void eval_dedup(const int8_t* board_225, int32_t& b_out, int32_t& w_out) {
        workers_[0]->load_board(board_225);
        workers_[0]->get_dedup_scores(b_out, w_out);
    }

    int search_multipv(
        const int8_t* board_225,
        int player,
        int time_limit_ms,
        int max_depth,
        int max_pv,
        int* out_moves,
        int* out_scores,
        int* out_stats_7  // [nodes, vcf_nodes, depth, score, found_vcf, found_vct, used_cf]
    ) {
        int side = (player == 1) ? 0 : 1;
        stop_flag_.store(false, std::memory_order_relaxed);

        int n_threads = static_cast<int>(workers_.size());
        for (int i = 0; i < n_threads; ++i) {
            workers_[i]->load_board(board_225);
        }

        std::vector<std::thread> helpers;
        std::vector<int> dummy_m(16), dummy_s(16);
        // Launch Lazy SMP helper threads if n_threads > 1 and time_limit_ms >= 5
        if (n_threads > 1 && time_limit_ms >= 5) {
            for (int t = 1; t < n_threads; ++t) {
                helpers.emplace_back([&, t]() {
                    int lm[16], ls[16];
                    workers_[t]->search_multipv(side, time_limit_ms, max_depth, 1, lm, ls, t, false);
                });
            }
        }

        int count = workers_[0]->search_multipv(
            side, time_limit_ms, max_depth, max_pv, out_moves, out_scores, 0, true
        );
        stop_flag_.store(true, std::memory_order_relaxed);
        for (auto& th : helpers) th.join();

        int total_nodes = 0;
        for (int i = 0; i < n_threads; ++i) total_nodes += workers_[i]->nodes();

        if (out_stats_7) {
            out_stats_7[0] = total_nodes;
            out_stats_7[1] = workers_[0]->vcf_nodes();
            out_stats_7[2] = workers_[0]->depth_reached();
            out_stats_7[3] = (count > 0) ? out_scores[0] : 0;
            out_stats_7[4] = workers_[0]->found_vcf() ? 1 : 0;
            out_stats_7[5] = workers_[0]->found_vct() ? 1 : 0;
            out_stats_7[6] = workers_[0]->used_cf_defense() ? 1 : 0;
        }
        return count;
    }

private:
    MixConfig cfg_;
    std::unique_ptr<SharedTables> shared_;
    std::atomic<bool> stop_flag_{false};
    std::vector<std::unique_ptr<Worker>> workers_;
};

}  // namespace geminimix

extern "C" {

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

API void* gmix_create(int dedup_weight_pct, int enable_vct, int enable_cf_defense,
                      int regime_gating, int num_threads) {
    geminimix::MixConfig cfg;
    cfg.dedup_weight_pct = dedup_weight_pct;
    cfg.enable_vct = (enable_vct != 0);
    cfg.enable_cf_defense = (enable_cf_defense != 0);
    cfg.regime_gating = (regime_gating != 0);
    cfg.num_threads = num_threads;
    return new geminimix::MixtureEngine(cfg);
}

API void gmix_destroy(void* ptr) {
    delete static_cast<geminimix::MixtureEngine*>(ptr);
}

API void gmix_clear(void* ptr) {
    static_cast<geminimix::MixtureEngine*>(ptr)->clear_tables();
}

API void gmix_eval_dedup(void* ptr, const int8_t* board_225, int32_t* out_bw_2) {
    int32_t b = 0, w = 0;
    static_cast<geminimix::MixtureEngine*>(ptr)->eval_dedup(board_225, b, w);
    out_bw_2[0] = b;
    out_bw_2[1] = w;
}

API int gmix_search_multipv(
    void* ptr,
    const int8_t* board_225,
    int player,
    int time_limit_ms,
    int max_depth,
    int max_pv,
    int* out_moves,
    int* out_scores,
    int* out_stats_7
) {
    return static_cast<geminimix::MixtureEngine*>(ptr)->search_multipv(
        board_225, player, time_limit_ms, max_depth, max_pv, out_moves, out_scores, out_stats_7
    );
}

}  // extern "C"
