// nnue_datagen.cpp: High-Throughput 8-Thread Parallel Self-Play Data Generator for GomokuMixNNUE
//
// Generates diverse, high-quality 15x15 Freestyle Gomoku games using our proven
// bitboard PVS + 14-ply VCF engine (identical evaluator & tactical core to GeminiApexV2),
// or optionally a trained GomokuMixNNUE binary weight file for Gen 1 / Gen 2 bootstrapping!
//
// Binary sample format (256 bytes per record, fixed-size packed, zero parsing overhead):
//   uint8_t  board[225]      : 0=empty, 1=black, 2=white
//   uint8_t  side_to_move    : 0=black, 1=white
//   uint8_t  best_move       : 0..224
//   int8_t   outcome         : -1=loss, 0=draw, +1=win (from side_to_move perspective)
//   int32_t  search_score    : PVS centipawn score from side_to_move perspective
//   int32_t  game_id         : unique game ID (for leakage-free train/val split!)
//   uint16_t ply             : stone count on board
//   uint16_t flags           : bit0 = forced/tactical, bit1 = noisy_move_skipped
//   uint8_t  pad[16]         : reserved / alignment to 256 bytes

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace nnuedata {

static constexpr int N = 15;
static constexpr int CELLS = N * N;  // 225
static constexpr int DR[4] = {0, 1, 1, 1};
static constexpr int DC[4] = {1, 0, 1, -1};
static constexpr int MAX_LINES = 96;

static constexpr int INF_SCORE = 10000000;
static constexpr int MATE_SCORE = 5000000;
static constexpr int WIN_SOON_SCORE = 2000000;

// NNUE-V3-Q16 constants (must match nnue_train_v3.py & gemini_nnue_v3.cpp BIT-EXACTLY!)
static constexpr int NNUE_NUM_CANON = 3321;
static constexpr int NNUE_C = 32;
static constexpr int NNUE_THREAT_DIM = 16;
static constexpr int NNUE_IN_DIM = NNUE_C * 4 + NNUE_THREAT_DIM;  // 144
static constexpr int NNUE_H1 = 64;
static constexpr int NNUE_H2 = 32;
static constexpr int NNUE_POL_H = 16;
static constexpr uint32_t NNUE_MAGIC = 0x474D4E33u;  // "GMN3"
static constexpr int16_t Q_SCALE_I16 = 512;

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

struct BitBoard {
    uint64_t w[4];
    inline void clear() { w[0] = w[1] = w[2] = w[3] = 0; }
    inline void set(int pos) { w[pos >> 6] |= (1ULL << (pos & 63)); }
    inline void reset(int pos) { w[pos >> 6] &= ~(1ULL << (pos & 63)); }
    inline bool test(int pos) const { return (w[pos >> 6] >> (pos & 63)) & 1ULL; }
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
// Global Precomputed Tables (including exact 3,321 mirror-canonical LUT!)
// ---------------------------------------------------------------------------
static uint8_t g_pat_lut[65536];
static uint16_t g_canon_lut[65536];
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

static void init_tables() {
    // 1. Build exact ternary -> mirror-canonical ID map (0..3320):
    //    t = sum_{i=0..7} s[i] * 3^i where s[0..3] = left(-4..-1), s[4..7] = right(+1..+4)
    //    mirror swaps (0<->7, 1<->6, 2<->5, 3<->4).
    //    ID 0 is strictly reserved for invalid/dead/all-empty-unplayable (or own8=0,blk8=0 -> ID 0!).
    static uint16_t tern_to_canon[6561];
    std::memset(tern_to_canon, 0xFF, sizeof(tern_to_canon));
    uint16_t next_id = 0;
    int p3[8] = {1, 3, 9, 27, 81, 243, 729, 2187};
    for (int t = 0; t < 6561; ++t) {
        if (tern_to_canon[t] != 0xFFFF) continue;
        int d[8], tmp = t;
        for (int i = 0; i < 8; ++i) { d[i] = tmp % 3; tmp /= 3; }
        int rev = 0;
        for (int i = 0; i < 8; ++i) rev += d[7 - i] * p3[i];
        uint16_t cid = next_id++;
        tern_to_canon[t] = cid;
        tern_to_canon[rev] = cid;
    }
    // Sanity: next_id == 3321 (6561 + 81) / 2 = 3321!
    if (next_id != NNUE_NUM_CANON) {
        std::fprintf(stderr, "FATAL: canon count %u != %d\n", next_id, NNUE_NUM_CANON);
        std::exit(1);
    }

    uint8_t w[9];
    for (int own8 = 0; own8 < 256; ++own8) {
        for (int blk8 = 0; blk8 < 256; ++blk8) {
            int idx = (own8 << 8) | blk8;
            if (own8 & blk8) {
                g_pat_lut[idx] = PAT_DEAD;
                g_canon_lut[idx] = 0;
                continue;
            }
            w[4] = 1;
            int tern = 0;
            for (int k = 0; k < 4; ++k) {
                uint8_t v = (own8 & (1 << k)) ? 1 : ((blk8 & (1 << k)) ? 2 : 0);
                w[k] = v;
                tern += v * p3[k];
            }
            for (int k = 0; k < 4; ++k) {
                uint8_t v = (own8 & (1 << (4 + k))) ? 1 : ((blk8 & (1 << (4 + k))) ? 2 : 0);
                w[5 + k] = v;
                tern += v * p3[4 + k];
            }
            g_pat_lut[idx] = classify_window_9(w);
            g_canon_lut[idx] = tern_to_canon[tern];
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

    uint64_t seed = 0x20261202DEADBEEFULL;
    for (int c = 0; c < 2; ++c)
        for (int i = 0; i < CELLS; ++i) g_zobrist[c][i] = splitmix64(seed);
    g_zobrist_side = splitmix64(seed);
}

static constexpr int PAT_SCORE[11] = {
    0, 3, 14, 58, 118, 98, 540, 660, 740, 4400, 50000
};

struct CellEval { uint8_t cat; int score; };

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
// Optional Loaded GomokuMixNNUE Weights (for Gen 1 / Gen 2 self-play!)
// ---------------------------------------------------------------------------
struct NNUEWeights {
    bool loaded = false;
    alignas(32) int16_t T_own[NNUE_NUM_CANON][NNUE_C];
    alignas(32) int16_t T_opp[NNUE_NUM_CANON][NNUE_C];
    alignas(32) int16_t b_cell[NNUE_C];

    alignas(32) int16_t W1[NNUE_H1][NNUE_IN_DIM];
    alignas(32) float b1[NNUE_H1];
    alignas(32) int16_t W2[NNUE_H2][NNUE_H1];
    alignas(32) float b2[NNUE_H2];
    alignas(32) float W3[NNUE_H2];
    float b3 = 0.0f;

    alignas(32) int16_t Wp1[NNUE_POL_H][NNUE_C * 2];
    alignas(32) float bp1[NNUE_POL_H];
    alignas(32) float Wp2[NNUE_POL_H];
    float bp2 = 0.0f;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0, version = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&version), 4);
        if (magic != NNUE_MAGIC || version != 3) return false;
        f.read(reinterpret_cast<char*>(T_own), sizeof(T_own));
        f.read(reinterpret_cast<char*>(T_opp), sizeof(T_opp));
        f.read(reinterpret_cast<char*>(b_cell), sizeof(b_cell));
        f.read(reinterpret_cast<char*>(W1), sizeof(W1));
        f.read(reinterpret_cast<char*>(b1), sizeof(b1));
        f.read(reinterpret_cast<char*>(W2), sizeof(W2));
        f.read(reinterpret_cast<char*>(b2), sizeof(b2));
        f.read(reinterpret_cast<char*>(W3), sizeof(W3));
        f.read(reinterpret_cast<char*>(&b3), sizeof(b3));
        f.read(reinterpret_cast<char*>(Wp1), sizeof(Wp1));
        f.read(reinterpret_cast<char*>(bp1), sizeof(bp1));
        f.read(reinterpret_cast<char*>(Wp2), sizeof(Wp2));
        f.read(reinterpret_cast<char*>(&bp2), sizeof(bp2));
        loaded = f.good();
        return loaded;
    }
};

static inline int32_t avx2_dot_i16(const int16_t* a, const int16_t* b, int n) {
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 16) {
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(b + i))
        ));
    }
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

static inline int32_t avx2_dot_i16_pair32(const int16_t* w64, const int16_t* a32, const int16_t* b32) {
    __m256i acc = _mm256_madd_epi16(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(w64)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(a32)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(w64 + 16)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(a32 + 16))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(w64 + 32)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(b32))));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(w64 + 48)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(b32 + 16))));
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

static inline void avx2_add_i16_to_i32_32(int32_t* dst32, __m256i v0, __m256i v1) {
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32),
        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v0))));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 8),
        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 8)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v0, 1))));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 16),
        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 16)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v1))));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 24),
        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 24)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v1, 1))));
}

static inline void avx2_sub_i16_from_i32_32(int32_t* dst32, __m256i v0, __m256i v1) {
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32),
        _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v0))));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 8),
        _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 8)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v0, 1))));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 16),
        _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 16)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v1))));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 24),
        _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 24)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v1, 1))));
}

// ---------------------------------------------------------------------------
// Packed Binary Sample (Exact 256 Bytes)
// ---------------------------------------------------------------------------
#pragma pack(push, 1)
struct SampleRecord {
    uint8_t board[CELLS];   // 0=empty, 1=black, 2=white
    uint8_t side_to_move;   // 0=black, 1=white
    uint8_t best_move;      // 0..224
    int8_t outcome;         // -1, 0, +1 from side_to_move perspective
    int32_t search_score;   // centipawns from side_to_move perspective
    int32_t game_id;
    uint16_t ply;
    uint16_t flags;
    uint8_t pad[16];
};
#pragma pack(pop)
static_assert(sizeof(SampleRecord) == 256, "SampleRecord must be 256 bytes");

// ---------------------------------------------------------------------------
// Fast Per-Thread Self-Play Searcher (Handcrafted or NNUE!)
// ---------------------------------------------------------------------------
struct TTEntry {
    uint64_t key;
    int32_t score;
    int16_t move;
    int8_t depth;
    uint8_t flag;
};

struct VCFEntry {
    uint64_t key;
    int16_t move;
    int8_t depth;
    uint8_t result;
};

static constexpr int LOCAL_TT_SIZE = 1 << 18;  // 256K entries per game worker (4 MB)
static constexpr int LOCAL_TT_MASK = LOCAL_TT_SIZE - 1;
static constexpr int LOCAL_VCF_SIZE = 1 << 16;
static constexpr int LOCAL_VCF_MASK = LOCAL_VCF_SIZE - 1;

class SelfPlayWorker {
public:
    SelfPlayWorker(const NNUEWeights* nnue, uint64_t seed)
        : nnue_(nnue), rng_(seed), tt_(LOCAL_TT_SIZE), vcf_tt_(LOCAL_VCF_SIZE) {
        reset_game();
    }

    void reset_game() {
        std::memset(board_, -1, sizeof(board_));
        std::memset(line_bits_, 0, sizeof(line_bits_));
        std::memset(neighbor_cnt_, 0, sizeof(neighbor_cnt_));
        occ_bb_.clear();
        near_bb_.clear();
        for (int c = 0; c < 2; ++c)
            for (int k = 0; k < 9; ++k) cat_bb_[c][k].clear();
        std::memset(pat_, 0, sizeof(pat_));
        std::memset(canon_, 0, sizeof(canon_));
        std::memset(cat_, 0, sizeof(cat_));
        std::memset(cell_score_, 0, sizeof(cell_score_));
        std::memset(cat_count_, 0, sizeof(cat_count_));
        total_score_[0] = total_score_[1] = 0;
        std::memset(cell_feat_, 0, sizeof(cell_feat_));
        std::memset(acc_sum_, 0, sizeof(acc_sum_));
        std::memset(acc_sq_, 0, sizeof(acc_sq_));
        std::memset(cell_active_, 0, sizeof(cell_active_));
        std::memset(tt_.data(), 0, tt_.size() * sizeof(TTEntry));
        std::memset(vcf_tt_.data(), 0, vcf_tt_.size() * sizeof(VCFEntry));
        std::memset(history_, 0, sizeof(history_));
        std::memset(killers_, -1, sizeof(killers_));
        std::memset(countermove_, -1, sizeof(countermove_));
        hash_ = 0;
        stone_count_ = 0;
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
            if (++neighbor_cnt_[np] == 1 && board_[np] == -1) {
                near_bb_.set(np);
                if (nnue_on()) activate_nnue_cell(np);
            }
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
            if (--neighbor_cnt_[np] == 0) {
                near_bb_.reset(np);
                if (nnue_on()) deactivate_nnue_cell(np);
            }
        }
        if (neighbor_cnt_[pos] > 0) near_bb_.set(pos);
        for (int col = 0; col < 2; ++col) {
            for (int d = 0; d < 4; ++d) {
                uint8_t lid = g_cell_line[pos][d];
                if (lid == 0) {
                    pat_[col][pos][d] = PAT_DEAD;
                    if (nnue_on()) canon_[col][pos][d] = 0;
                } else {
                    uint8_t bit = g_cell_bit[pos][d];
                    uint32_t o = line_bits_[lid][col];
                    uint32_t x = line_bits_[lid][col ^ 1] | g_wall_bits[lid];
                    int idx = ((((o >> (bit - 4)) & 0xFu) | (((o >> (bit + 1)) & 0xFu) << 4)) << 8) |
                              (((x >> (bit - 4)) & 0xFu) | (((x >> (bit + 1)) & 0xFu) << 4));
                    pat_[col][pos][d] = g_pat_lut[idx];
                    if (nnue_on()) canon_[col][pos][d] = g_canon_lut[idx];
                }
            }
            CellEval ce = combine_patterns(pat_[col][pos]);
            cat_[col][pos] = ce.cat;
            cell_score_[col][pos] = ce.score;
            ++cat_count_[col][ce.cat];
            cat_bb_[col][ce.cat].set(pos);
            total_score_[col] += ce.score;
        }
        if (nnue_on() && neighbor_cnt_[pos] > 0) activate_nnue_cell(pos);
        refresh_affected_lines(pos);
    }

    bool check_win_at(int pos, int color) const {
        int r = pos / N, c = pos % N;
        for (int d = 0; d < 4; ++d) {
            int cnt = 1;
            for (int s = 1; s <= 4; ++s) {
                int nr = r + s * DR[d], nc = c + s * DC[d];
                if (nr >= 0 && nr < N && nc >= 0 && nc < N && board_[nr * N + nc] == color) ++cnt;
                else break;
            }
            for (int s = 1; s <= 4; ++s) {
                int nr = r - s * DR[d], nc = c - s * DC[d];
                if (nr >= 0 && nr < N && nc >= 0 && nc < N && board_[nr * N + nc] == color) ++cnt;
                else break;
            }
            if (cnt >= 5) return true;
        }
        return false;
    }

    // Play 1 full self-play game and append filtered training records to out_records
    int play_game(int game_id, int search_depth, int node_cap, std::vector<SampleRecord>& out_records) {
        reset_game();

        // Diverse randomized 3-stone opening (around center, including both standard & asymmetric openings!)
        int center = 7 * N + 7;
        make_move(center, 0);
        int w_r = 6 + static_cast<int>(rng_() % 3);
        int w_c = 6 + static_cast<int>(rng_() % 3);
        while (w_r == 7 && w_c == 7) {
            w_r = 6 + static_cast<int>(rng_() % 3);
            w_c = 6 + static_cast<int>(rng_() % 3);
        }
        int last_move = w_r * N + w_c;
        make_move(last_move, 1);

        // 3rd stone (Black) within 5x5 of center (or occasionally 7x7)
        int rad = (rng_() % 5 == 0) ? 3 : 2;
        int b2 = last_move;
        while (board_[b2] != -1) {
            int br = 7 - rad + static_cast<int>(rng_() % (2 * rad + 1));
            int bc = 7 - rad + static_cast<int>(rng_() % (2 * rad + 1));
            b2 = br * N + bc;
        }
        make_move(b2, 0);
        last_move = b2;

        // Occasionally add a 4th random near move (30% of games) for extra opening diversity!
        int side = 1;
        if (rng_() % 10 < 3) {
            int cands[64], n_c = 0;
            near_bb_.for_each_bit([&](int i) { if (n_c < 64) cands[n_c++] = i; });
            if (n_c > 0) {
                int m4 = cands[rng_() % n_c];
                make_move(m4, 1);
                last_move = m4;
                side = 0;
            }
        }

        std::vector<SampleRecord> game_recs;
        game_recs.reserve(80);
        int winner = -1;  // -1=draw, 0=black, 1=white

        for (int step = 0; step < 190 && stone_count_ < CELLS; ++step) {
            int best_score = 0;
            int chosen_move = -1;
            int played_move = -1;
            bool is_forced = false;
            bool is_noisy = false;

            // Check instantaneous tactical moves
            int opp = side ^ 1;
            if (cat_count_[side][CAT_WIN] > 0) {
                chosen_move = cat_bb_[side][CAT_WIN].first_bit();
                best_score = MATE_SCORE;
                is_forced = true;
            } else if (cat_count_[opp][CAT_WIN] > 0) {
                chosen_move = find_best_in_bb(cat_bb_[opp][CAT_WIN], side);
                best_score = (cat_count_[opp][CAT_WIN] >= 2) ? -MATE_SCORE + 2 : 0;
                is_forced = true;
            } else if (cat_count_[side][CAT_OPEN_FOUR] > 0) {
                chosen_move = find_best_in_bb(cat_bb_[side][CAT_OPEN_FOUR], side);
                best_score = MATE_SCORE - 2;
                is_forced = true;
            } else {
                // Quick 14-ply VCF check (suspend NNUE updates for zero overhead!)
                int vcf_m = -1, vcf_b = 12000;
                nnue_suspended_ = true;
                bool has_vcf = vcf_search(side, 0, 14, vcf_m, vcf_b);
                nnue_suspended_ = false;
                if (has_vcf && vcf_m >= 0) {
                    chosen_move = vcf_m;
                    best_score = MATE_SCORE - 8;
                    is_forced = true;
                } else {
                    // Full PVS iterative deepening up to search_depth / node_cap!
                    int second_move = -1, second_score = -INF_SCORE;
                    chosen_move = search_move(side, search_depth, node_cap, last_move,
                                              best_score, second_move, second_score);
                    // Controlled exploration on early-midgame moves (plies 3..14) for rich diverse positions:
                    // Pick 2nd-best move with 18% probability if it is within 400 cp of best_move!
                    if (stone_count_ <= 14 && second_move >= 0 &&
                        std::abs(best_score) < WIN_SOON_SCORE / 4 &&
                        (best_score - second_score) <= 450 &&
                        (rng_() % 100) < 22) {
                        played_move = second_move;
                        is_noisy = true;
                    }
                }
            }

            if (chosen_move < 0 || board_[chosen_move] != -1) break;
            if (played_move < 0) played_move = chosen_move;

            // Record EVERY non-trivial position (including quiet & tactical non-immediate-5 positions,
            // labeling with the TRUE greedy best_move and deep search_score!)
            if (!is_forced && stone_count_ >= 4 && std::abs(best_score) < MATE_SCORE - 500) {
                SampleRecord rec;
                std::memset(&rec, 0, sizeof(rec));
                for (int i = 0; i < CELLS; ++i) {
                    rec.board[i] = (board_[i] == -1) ? 0 : static_cast<uint8_t>(board_[i] + 1);
                }
                rec.side_to_move = static_cast<uint8_t>(side);
                rec.best_move = static_cast<uint8_t>(chosen_move);
                rec.search_score = best_score;
                rec.game_id = game_id;
                rec.ply = static_cast<uint16_t>(stone_count_);
                rec.flags = is_noisy ? 2 : 0;
                game_recs.push_back(rec);
            }

            make_move(played_move, side);
            last_move = played_move;
            if (check_win_at(played_move, side)) {
                winner = side;
                break;
            }
            side ^= 1;
        }

        // Fill true game outcome from each sample's side_to_move perspective!
        for (auto& rec : game_recs) {
            if (winner == -1) rec.outcome = 0;
            else rec.outcome = (winner == rec.side_to_move) ? 1 : -1;
            out_records.push_back(rec);
        }
        return static_cast<int>(game_recs.size());
    }

private:
    const NNUEWeights* nnue_;
    std::mt19937_64 rng_;

    int8_t board_[CELLS];
    uint32_t line_bits_[MAX_LINES][2];
    uint8_t neighbor_cnt_[CELLS];
    BitBoard occ_bb_;
    BitBoard near_bb_;
    BitBoard cat_bb_[2][9];

    uint8_t pat_[2][CELLS][4];
    uint16_t canon_[2][CELLS][4];
    uint8_t cat_[2][CELLS];
    int32_t cell_score_[2][CELLS];
    int32_t cat_count_[2][9];
    int32_t total_score_[2];
    uint64_t hash_;
    int stone_count_;

    // Incremental NNUE state (per-cell features & global accumulators!)
    alignas(32) int16_t cell_feat_[2][CELLS][NNUE_C];
    alignas(32) int32_t acc_sum_[2][NNUE_C];
    alignas(32) int32_t acc_sq_[2][NNUE_C];
    uint8_t cell_active_[CELLS];
    bool nnue_suspended_ = false;
    inline bool nnue_on() const { return !nnue_suspended_ && nnue_ && nnue_->loaded; }

    std::vector<TTEntry> tt_;
    std::vector<VCFEntry> vcf_tt_;
    int32_t history_[2][CELLS];
    int16_t killers_[32][2];
    int16_t countermove_[2][CELLS];
    int nodes_ = 0;
    int node_cap_ = 12000;

    inline void compute_nnue_cell_regs(int pos, __m256i& b0, __m256i& b1, __m256i& w0, __m256i& w1) const {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vmax = _mm256_set1_epi16(Q_SCALE_I16);
        const uint16_t* cb = canon_[0][pos];
        const uint16_t* cw = canon_[1][pos];
        b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(nnue_->b_cell));
        b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(nnue_->b_cell + 16));
        w0 = b0; w1 = b1;
        for (int d = 0; d < 4; ++d) {
            const int16_t* ob = nnue_->T_own[cb[d]]; const int16_t* xb = nnue_->T_opp[cw[d]];
            const int16_t* ow = nnue_->T_own[cw[d]]; const int16_t* xw = nnue_->T_opp[cb[d]];
            b0 = _mm256_adds_epi16(b0, _mm256_load_si256(reinterpret_cast<const __m256i*>(ob)));
            b1 = _mm256_adds_epi16(b1, _mm256_load_si256(reinterpret_cast<const __m256i*>(ob + 16)));
            b0 = _mm256_adds_epi16(b0, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb)));
            b1 = _mm256_adds_epi16(b1, _mm256_load_si256(reinterpret_cast<const __m256i*>(xb + 16)));
            w0 = _mm256_adds_epi16(w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(ow)));
            w1 = _mm256_adds_epi16(w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(ow + 16)));
            w0 = _mm256_adds_epi16(w0, _mm256_load_si256(reinterpret_cast<const __m256i*>(xw)));
            w1 = _mm256_adds_epi16(w1, _mm256_load_si256(reinterpret_cast<const __m256i*>(xw + 16)));
        }
        b0 = _mm256_min_epi16(vmax, _mm256_max_epi16(zero, b0));
        b1 = _mm256_min_epi16(vmax, _mm256_max_epi16(zero, b1));
        w0 = _mm256_min_epi16(vmax, _mm256_max_epi16(zero, w0));
        w1 = _mm256_min_epi16(vmax, _mm256_max_epi16(zero, w1));
    }

    static inline __m256i sq_q128(__m256i v) {
        __m256i s = _mm256_srli_epi16(v, 2);
        return _mm256_mullo_epi16(s, s);
    }

    inline void recompute_cell_canon(int pos) {
        for (int col = 0; col < 2; ++col) {
            for (int d = 0; d < 4; ++d) {
                uint8_t lid = g_cell_line[pos][d];
                if (lid == 0) {
                    canon_[col][pos][d] = 0;
                } else {
                    uint8_t bit = g_cell_bit[pos][d];
                    uint32_t o = line_bits_[lid][col];
                    uint32_t x = line_bits_[lid][col ^ 1] | g_wall_bits[lid];
                    int idx = ((((o >> (bit - 4)) & 0xFu) | (((o >> (bit + 1)) & 0xFu) << 4)) << 8) |
                              (((x >> (bit - 4)) & 0xFu) | (((x >> (bit + 1)) & 0xFu) << 4));
                    canon_[col][pos][d] = g_canon_lut[idx];
                }
            }
        }
    }

    inline void activate_nnue_cell(int pos) {
        if (cell_active_[pos]) return;
        cell_active_[pos] = 1;
        recompute_cell_canon(pos);
        __m256i b0, b1, w0, w1;
        compute_nnue_cell_regs(pos, b0, b1, w0, w1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(cell_feat_[0][pos]), b0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(cell_feat_[0][pos] + 16), b1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(cell_feat_[1][pos]), w0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(cell_feat_[1][pos] + 16), w1);
        avx2_add_i16_to_i32_32(acc_sum_[0], b0, b1);
        avx2_add_i16_to_i32_32(acc_sum_[1], w0, w1);
        avx2_add_i16_to_i32_32(acc_sq_[0], sq_q128(b0), sq_q128(b1));
        avx2_add_i16_to_i32_32(acc_sq_[1], sq_q128(w0), sq_q128(w1));
    }

    inline void deactivate_nnue_cell(int pos) {
        if (!cell_active_[pos]) return;
        cell_active_[pos] = 0;
        __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(cell_feat_[0][pos]));
        __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(cell_feat_[0][pos] + 16));
        __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(cell_feat_[1][pos]));
        __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(cell_feat_[1][pos] + 16));
        avx2_sub_i16_from_i32_32(acc_sum_[0], b0, b1);
        avx2_sub_i16_from_i32_32(acc_sum_[1], w0, w1);
        avx2_sub_i16_from_i32_32(acc_sq_[0], sq_q128(b0), sq_q128(b1));
        avx2_sub_i16_from_i32_32(acc_sq_[1], sq_q128(w0), sq_q128(w1));
    }

    inline void update_nnue_cell(int pos) {
        if (!cell_active_[pos]) return;
        __m256i ob0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(cell_feat_[0][pos]));
        __m256i ob1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(cell_feat_[0][pos] + 16));
        __m256i ow0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(cell_feat_[1][pos]));
        __m256i ow1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(cell_feat_[1][pos] + 16));
        __m256i b0, b1, w0, w1;
        compute_nnue_cell_regs(pos, b0, b1, w0, w1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(cell_feat_[0][pos]), b0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(cell_feat_[0][pos] + 16), b1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(cell_feat_[1][pos]), w0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(cell_feat_[1][pos] + 16), w1);
        avx2_add_i16_to_i32_32(acc_sum_[0], _mm256_sub_epi16(b0, ob0), _mm256_sub_epi16(b1, ob1));
        avx2_add_i16_to_i32_32(acc_sum_[1], _mm256_sub_epi16(w0, ow0), _mm256_sub_epi16(w1, ow1));
        avx2_add_i16_to_i32_32(acc_sq_[0], _mm256_sub_epi16(sq_q128(b0), sq_q128(ob0)), _mm256_sub_epi16(sq_q128(b1), sq_q128(ob1)));
        avx2_add_i16_to_i32_32(acc_sq_[1], _mm256_sub_epi16(sq_q128(w0), sq_q128(ow0)), _mm256_sub_epi16(sq_q128(w1), sq_q128(ow1)));
    }

    inline void remove_cell_contribution(int pos) {
        if (nnue_on()) deactivate_nnue_cell(pos);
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

    inline void refresh_affected_lines(int pos) {
        const bool use_nnue = nnue_on();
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
                int idx0 = ((((o0 >> (bit - 4)) & 0xFu) | (((o0 >> (bit + 1)) & 0xFu) << 4)) << 8) |
                           (((x0 >> (bit - 4)) & 0xFu) | (((x0 >> (bit + 1)) & 0xFu) << 4));
                int idx1 = ((((o1 >> (bit - 4)) & 0xFu) | (((o1 >> (bit + 1)) & 0xFu) << 4)) << 8) |
                           (((x1 >> (bit - 4)) & 0xFu) | (((x1 >> (bit + 1)) & 0xFu) << 4));
                uint8_t p0 = g_pat_lut[idx0];
                uint8_t p1 = g_pat_lut[idx1];
                if (p0 != pat_[0][npos][d]) { pat_[0][npos][d] = p0; update_cell_combined(npos, 0); }
                if (p1 != pat_[1][npos][d]) { pat_[1][npos][d] = p1; update_cell_combined(npos, 1); }
                if (use_nnue) {
                    uint16_t c0 = g_canon_lut[idx0];
                    uint16_t c1 = g_canon_lut[idx1];
                    if (c0 != canon_[0][npos][d] || c1 != canon_[1][npos][d]) {
                        canon_[0][npos][d] = c0;
                        canon_[1][npos][d] = c1;
                        update_nnue_cell(npos);
                    }
                }
            }
        }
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

    inline int evaluate(int side) const {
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

        if (nnue_ && nnue_->loaded) {
            alignas(32) int16_t inp_q[NNUE_IN_DIM];
            for (int k = 0; k < NNUE_C; ++k) {
                inp_q[k] = static_cast<int16_t>(std::min<int32_t>(16000, acc_sum_[side][k] >> 5));
                inp_q[NNUE_C + k] = static_cast<int16_t>(std::min<int32_t>(16000, acc_sq_[side][k] >> 9));
                inp_q[NNUE_C * 2 + k] = static_cast<int16_t>(std::min<int32_t>(16000, acc_sum_[opp][k] >> 5));
                inp_q[NNUE_C * 3 + k] = static_cast<int16_t>(std::min<int32_t>(16000, acc_sq_[opp][k] >> 9));
            }
            int off = NNUE_C * 4;
            for (int c = 2; c <= 8; ++c) inp_q[off++] = static_cast<int16_t>(std::min(4, cat_count_[side][c]) * 64);
            for (int c = 2; c <= 8; ++c) inp_q[off++] = static_cast<int16_t>(std::min(4, cat_count_[opp][c]) * 64);
            inp_q[off++] = static_cast<int16_t>((stone_count_ * 256) / 100);
            inp_q[off++] = (side == 0) ? 256 : 0;

            constexpr float inv_q1 = 1.0f / (512.0f * 256.0f);
            alignas(32) int16_t h1_q[NNUE_H1];
            for (int i = 0; i < NNUE_H1; ++i) {
                float v = static_cast<float>(avx2_dot_i16(nnue_->W1[i], inp_q, NNUE_IN_DIM)) * inv_q1 + nnue_->b1[i];
                if (v <= 0.0f) h1_q[i] = 0;
                else if (v >= 4.0f) h1_q[i] = 1024;
                else h1_q[i] = static_cast<int16_t>(v * 256.0f + 0.5f);
            }
            float logit = nnue_->b3;
            for (int i = 0; i < NNUE_H2; ++i) {
                float v = static_cast<float>(avx2_dot_i16(nnue_->W2[i], h1_q, NNUE_H1)) * inv_q1 + nnue_->b2[i];
                if (v > 0.0f) { if (v > 4.0f) v = 4.0f; logit += nnue_->W3[i] * v; }
            }
            int score = static_cast<int>(logit * 1200.0f);
            return std::max(-WIN_SOON_SCORE / 2, std::min(WIN_SOON_SCORE / 2, score));
        }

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

    bool vcf_search(int att, int depth, int max_depth, int& out_move, int& node_budget) {
        if (node_budget <= 0) return false;
        --node_budget;
        const int def = att ^ 1;
        if (cat_count_[att][CAT_WIN] > 0) { out_move = cat_bb_[att][CAT_WIN].first_bit(); return true; }
        if (depth >= max_depth || cat_count_[def][CAT_WIN] >= 2) return false;
        uint64_t key = hash_ ^ (att ? g_zobrist_side : 0ULL);
        VCFEntry& slot = vcf_tt_[key & LOCAL_VCF_MASK];
        if (slot.key == key && slot.result != 0 && slot.depth >= max_depth - depth) {
            if (slot.result == 1) { out_move = slot.move; return true; }
            return false;
        }
        if (cat_count_[def][CAT_WIN] == 1) {
            int block = cat_bb_[def][CAT_WIN].first_bit();
            if (cat_[att][block] < CAT_BLOCKED_FOUR) return false;
            make_move(block, att);
            bool won = false;
            if (cat_count_[att][CAT_WIN] >= 2) won = true;
            else if (cat_count_[att][CAT_WIN] == 1) {
                int reply = cat_bb_[att][CAT_WIN].first_bit();
                make_move(reply, def);
                int dm = -1;
                won = vcf_search(att, depth + 2, max_depth, dm, node_budget);
                unmake_move(reply, def);
            }
            unmake_move(block, att);
            if (won) { out_move = block; slot = {key, static_cast<int16_t>(block), static_cast<int8_t>(max_depth - depth), 1}; return true; }
            if (node_budget > 0) slot = {key, -1, static_cast<int8_t>(max_depth - depth), 2};
            return false;
        }
        if (cat_count_[att][CAT_OPEN_FOUR] > 0) {
            int m = cat_bb_[att][CAT_OPEN_FOUR].first_bit();
            out_move = m; slot = {key, static_cast<int16_t>(m), static_cast<int8_t>(max_depth - depth), 1}; return true;
        }
        int cands[32], csc[32], nc = 0;
        cat_bb_[att][CAT_FOUR_THREE].for_each_bit([&](int i) { if (nc < 32) { cands[nc] = i; csc[nc++] = cell_score_[att][i] + 50000; } });
        cat_bb_[att][CAT_BLOCKED_FOUR].for_each_bit([&](int i) { if (nc < 32) { cands[nc] = i; csc[nc++] = cell_score_[att][i]; } });
        for (int i = 1; i < nc; ++i) {
            int m = cands[i], s = csc[i], j = i - 1;
            while (j >= 0 && csc[j] < s) { cands[j + 1] = cands[j]; csc[j + 1] = csc[j]; --j; }
            cands[j + 1] = m; csc[j + 1] = s;
        }
        int lim = std::min(nc, depth == 0 ? 16 : 8);
        for (int i = 0; i < lim; ++i) {
            int m = cands[i];
            make_move(m, att);
            bool won = false;
            if (cat_count_[att][CAT_WIN] >= 2) won = true;
            else if (cat_count_[att][CAT_WIN] == 1) {
                int reply = cat_bb_[att][CAT_WIN].first_bit();
                make_move(reply, def);
                int dm = -1;
                won = vcf_search(att, depth + 2, max_depth, dm, node_budget);
                unmake_move(reply, def);
            }
            unmake_move(m, att);
            if (won) { out_move = m; slot = {key, static_cast<int16_t>(m), static_cast<int8_t>(max_depth - depth), 1}; return true; }
            if (node_budget <= 0) return false;
        }
        slot = {key, -1, static_cast<int8_t>(max_depth - depth), 2};
        return false;
    }

    struct ScoredMove { int pos; int score; };

    inline float eval_cell_policy(int side, int pos) const {
        const int opp = side ^ 1;
        const int16_t* f_my = cell_feat_[side][pos];
        const int16_t* f_op = cell_feat_[opp][pos];
        constexpr float inv_qp = 1.0f / (512.0f * 512.0f);
        float out = nnue_->bp2;
        for (int i = 0; i < NNUE_POL_H; ++i) {
            float v = static_cast<float>(avx2_dot_i16_pair32(nnue_->Wp1[i], f_my, f_op)) * inv_qp + nnue_->bp1[i];
            if (v > 0.0f) { if (v > 4.0f) v = 4.0f; out += nnue_->Wp2[i] * v; }
        }
        return out;
    }

    int gen_moves(int side, int* out, int tt_move, int ply, int last_move, bool is_root) const {
        const int opp = side ^ 1;
        if (cat_count_[opp][CAT_WIN] > 0) {
            int c = 0; cat_bb_[opp][CAT_WIN].for_each_bit([&](int i) { out[c++] = i; }); return c;
        }
        BitBoard bb;
        int limit;
        if (cat_count_[opp][CAT_OPEN_FOUR] > 0) {
            bb = cat_bb_[side][CAT_BLOCKED_FOUR];
            bb.or_with(cat_bb_[side][CAT_FOUR_THREE]);
            cat_bb_[opp][CAT_OPEN_FOUR].for_each_bit([&](int i) {
                bb.set(i);
                for (int d = 0; d < 4; ++d) {
                    if (pat_[opp][i][d] >= PAT_OPEN_FOUR || pat_[opp][i][d] == PAT_BLOCKED_FOUR) {
                        const LineNeighbors& ln = g_line_nbrs[i][d];
                        for (uint8_t k = 0; k < ln.count; ++k) if (board_[ln.pos[k]] == -1) bb.set(ln.pos[k]);
                    }
                }
            });
            limit = is_root ? 24 : 16;
        } else {
            bb = near_bb_;
            limit = is_root ? 24 : (ply <= 2 ? 16 : (ply <= 4 ? 12 : 9));
        }

        ScoredMove buf[CELLS];
        int cnt = 0;
        int k0 = (ply < 32) ? killers_[ply][0] : -1;
        int k1 = (ply < 32) ? killers_[ply][1] : -1;
        int cm = (last_move >= 0 && last_move < CELLS) ? countermove_[side][last_move] : -1;
        bb.for_each_bit([&](int i) {
            int s = 0;
            if (i == tt_move) {
                s = 100000000;
            } else {
                uint8_t mc = cat_[side][i], oc = cat_[opp][i];
                s = (cell_score_[side][i] * 12) / 10 + (cell_score_[opp][i] * 115) / 100 + g_center_bonus[i];
                if (mc >= CAT_FOUR_THREE) s += 850000;
                else if (oc >= CAT_FOUR_THREE) s += 700000;
                else if (mc >= CAT_DOUBLE_THREE) s += 480000;
                else if (oc >= CAT_DOUBLE_THREE) s += 420000;
                else if (oc >= CAT_OPEN_FOUR) s += 550000;
                else if (mc == CAT_BLOCKED_FOUR) s += 130000;
                else if (mc == CAT_OPEN_THREE) s += 95000;
                else if (oc == CAT_OPEN_THREE) s += 88000;
                else if (oc == CAT_BLOCKED_FOUR) s += 60000;
                if (ply <= 2 && nnue_ && nnue_->loaded && cell_active_[i]) {
                    s += static_cast<int>(eval_cell_policy(side, i) * 12000.0f);
                }
                if (i == cm) s += 32000;
                if (last_move >= 0 && last_move < CELLS) {
                    uint8_t dist = g_cheb_dist[last_move][i];
                    if (dist <= 2) s += 9000;
                    else if (dist == 3) s += 3000;
                }
                if (i == k0) s += 26000;
                else if (i == k1) s += 16000;
                s += std::max(-15000, std::min(history_[side][i], 28000));
            }
            buf[cnt++] = {i, s};
        });
        int keep = std::min(cnt, limit);
        if (keep < cnt) {
            std::partial_sort(buf, buf + keep, buf + cnt,
                              [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
        } else {
            std::sort(buf, buf + cnt, [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
        }
        for (int i = 0; i < keep; ++i) out[i] = buf[i].pos;
        return keep;
    }

    int pvs(int side, int depth, int alpha, int beta, int ply, int last_move, bool last_forcing) {
        ++nodes_;
        if (nodes_ >= node_cap_) return 0;
        if (stone_count_ >= CELLS) return 0;
        const int opp = side ^ 1;
        if (cat_count_[side][CAT_WIN] > 0) return MATE_SCORE - ply;
        if (cat_count_[opp][CAT_WIN] >= 2) return -MATE_SCORE + ply + 1;
        if (cat_count_[opp][CAT_WIN] == 0 && cat_count_[side][CAT_OPEN_FOUR] > 0) return MATE_SCORE - ply - 2;
        if (ply == 1 && depth >= 1 && cat_count_[opp][CAT_WIN] == 0 &&
            (cat_count_[side][CAT_FOUR_THREE] > 0 || cat_count_[side][CAT_BLOCKED_FOUR] >= 2)) {
            int vm = -1, vb = 350;
            bool prev_s = nnue_suspended_;
            nnue_suspended_ = true;
            bool won = vcf_search(side, 0, 8, vm, vb);
            nnue_suspended_ = prev_s;
            if (won) return MATE_SCORE - ply - 6;
        }
        if (depth <= 0) return evaluate(side);

        bool is_pv = (beta - alpha > 1);
        int orig_alpha = alpha;
        uint64_t key = hash_ ^ (side ? g_zobrist_side : 0ULL);
        TTEntry& te = tt_[key & LOCAL_TT_MASK];
        int tt_move = -1;
        if (te.key == key && te.flag != 0) {
            if (te.move >= 0 && te.move < CELLS && board_[te.move] == -1) tt_move = te.move;
            if (!is_pv && te.depth >= depth) {
                int sc = te.score;
                if (sc > MATE_SCORE - 1000) sc -= ply;
                else if (sc < -MATE_SCORE + 1000) sc += ply;
                if (te.flag == 1) return sc;
                if (te.flag == 2 && sc >= beta) return sc;
                if (te.flag == 3 && sc <= alpha) return sc;
            }
        }

        int moves[CELLS];
        int nm = gen_moves(side, moves, tt_move, ply, last_move, false);
        if (nm == 0) return 0;
        bool single_forced = (nm == 1 && cat_count_[opp][CAT_WIN] == 1);
        bool urgent_o3 = (cat_count_[opp][CAT_OPEN_FOUR] > 0);
        int best_m = moves[0], best_s = -INF_SCORE;
        for (int i = 0; i < nm; ++i) {
            int m = moves[i];
            bool forcing = (cat_[side][m] >= CAT_BLOCKED_FOUR);
            make_move(m, side);
            int ext = (single_forced && ply < 12) ? 1 : ((forcing && !last_forcing && ply < 10 && depth <= 2) ? 1 : 0);
            int nd = depth - 1 + ext;
            int sc;
            if (i == 0) {
                sc = -pvs(opp, nd, -beta, -alpha, ply + 1, m, forcing);
            } else {
                int red = (depth >= 3 && i >= 5 && !forcing && !single_forced && !urgent_o3) ? 1 : 0;
                sc = -pvs(opp, nd - red, -alpha - 1, -alpha, ply + 1, m, forcing);
                if (nodes_ < node_cap_ && red > 0 && sc > alpha) sc = -pvs(opp, nd, -alpha - 1, -alpha, ply + 1, m, forcing);
                if (nodes_ < node_cap_ && sc > alpha && sc < beta) sc = -pvs(opp, nd, -beta, -alpha, ply + 1, m, forcing);
            }
            unmake_move(m, side);
            if (nodes_ >= node_cap_) return 0;
            if (sc > best_s) {
                best_s = sc; best_m = m;
                if (sc > alpha) {
                    alpha = sc;
                    if (alpha >= beta) {
                        if (ply < 32 && killers_[ply][0] != m) { killers_[ply][1] = killers_[ply][0]; killers_[ply][0] = static_cast<int16_t>(m); }
                        if (last_move >= 0 && last_move < CELLS) countermove_[side][last_move] = static_cast<int16_t>(m);
                        history_[side][m] = std::min(30000, history_[side][m] + depth * depth * 18);
                        break;
                    }
                }
            }
        }
        if (nodes_ < node_cap_) {
            int st = best_s;
            if (st > MATE_SCORE - 1000) st += ply;
            else if (st < -MATE_SCORE + 1000) st -= ply;
            uint8_t fl = (best_s <= orig_alpha) ? 3 : ((best_s >= beta) ? 2 : 1);
            te = {key, st, static_cast<int16_t>(best_m), static_cast<int8_t>(depth), fl};
        }
        return best_s;
    }

    int search_move(int side, int max_depth, int node_cap, int last_move,
                    int& out_score, int& out_second_move, int& out_second_score) {
        nodes_ = 0;
        node_cap_ = node_cap;
        int moves[CELLS];
        int nm = gen_moves(side, moves, -1, 0, last_move, true);
        if (nm == 0) { out_score = 0; return -1; }
        if (nm == 1) { out_score = evaluate(side); return moves[0]; }
        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < CELLS; ++i) history_[c][i] >>= 2;
        std::memset(killers_, -1, sizeof(killers_));

        int best_move = moves[0], best_score = 0;
        out_second_move = moves[1];
        out_second_score = -INF_SCORE;
        const int opp = side ^ 1;

        for (int d = 1; d <= max_depth; ++d) {
            int alpha = -INF_SCORE, beta = INF_SCORE;
            int iter_best = best_move, iter_best_s = -INF_SCORE;
            int iter_sec = moves[1], iter_sec_s = -INF_SCORE;
            for (int i = 0; i < nm; ++i) {
                int m = moves[i];
                bool forcing = (cat_[side][m] >= CAT_BLOCKED_FOUR);
                make_move(m, side);
                int nd = d - 1 + (forcing ? 1 : 0);
                int sc;
                if (i == 0) {
                    sc = -pvs(opp, nd, -beta, -alpha, 1, m, forcing);
                } else {
                    // For slot 1 on shallow depths, keep mild window to track accurate 2nd-move score
                    sc = -pvs(opp, nd, -alpha - 1, -alpha, 1, m, forcing);
                    if (nodes_ < node_cap_ && sc > alpha && sc < beta) {
                        sc = -pvs(opp, nd, -beta, -alpha, 1, m, forcing);
                    }
                }
                unmake_move(m, side);
                if (nodes_ >= node_cap_) break;
                if (sc > iter_best_s) {
                    iter_sec = iter_best; iter_sec_s = iter_best_s;
                    iter_best = m; iter_best_s = sc;
                    if (sc > alpha) alpha = sc;
                } else if (sc > iter_sec_s) {
                    iter_sec = m; iter_sec_s = sc;
                }
            }
            if (nodes_ >= node_cap_) break;
            best_move = iter_best;
            best_score = iter_best_s;
            out_second_move = iter_sec;
            out_second_score = iter_sec_s;
            for (int i = 1; i < nm; ++i) {
                if (moves[i] == best_move) {
                    std::memmove(&moves[1], &moves[0], i * sizeof(int));
                    moves[0] = best_move;
                    break;
                }
            }
            if (std::abs(best_score) >= MATE_SCORE - 100) break;
        }
        out_score = best_score;
        return best_move;
    }
};

}  // namespace nnuedata

int main(int argc, char** argv) {
    int num_games = 8000;
    int search_depth = 4;
    int node_cap = 14000;
    int num_threads = 8;
    uint64_t base_seed = 20261202ULL;
    std::string out_path = "E:\\gomoku\\gemini_strategy\\data\\gen0.bin";
    std::string nnue_path = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--games" && i + 1 < argc) num_games = std::atoi(argv[++i]);
        else if (a == "--depth" && i + 1 < argc) search_depth = std::atoi(argv[++i]);
        else if (a == "--nodes" && i + 1 < argc) node_cap = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) num_threads = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) base_seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--nnue" && i + 1 < argc) nnue_path = argv[++i];
    }

    nnuedata::init_tables();
    nnuedata::NNUEWeights weights;
    if (!nnue_path.empty()) {
        if (!weights.load(nnue_path)) {
            std::fprintf(stderr, "Failed to load NNUE weights: %s\n", nnue_path.c_str());
            return 1;
        }
        std::printf("Loaded NNUE weights from %s\n", nnue_path.c_str());
    }

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    if (!fout) {
        std::fprintf(stderr, "Failed to open output file: %s\n", out_path.c_str());
        return 1;
    }

    std::atomic<int> next_game{0};
    std::atomic<int> done_games{0};
    std::atomic<uint64_t> total_samples{0};
    std::mutex io_mtx;
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> threads;
    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            nnuedata::SelfPlayWorker worker(weights.loaded ? &weights : nullptr,
                                            base_seed + static_cast<uint64_t>(t) * 0x9e3779b97f4a7c15ULL);
            std::vector<nnuedata::SampleRecord> batch;
            batch.reserve(4096);
            while (true) {
                int gid = next_game.fetch_add(1, std::memory_order_relaxed);
                if (gid >= num_games) break;
                int added = worker.play_game(gid, search_depth, node_cap, batch);
                total_samples.fetch_add(static_cast<uint64_t>(added), std::memory_order_relaxed);
                int done = done_games.fetch_add(1, std::memory_order_relaxed) + 1;
                if (batch.size() >= 2048 || done == num_games) {
                    std::lock_guard<std::mutex> lk(io_mtx);
                    fout.write(reinterpret_cast<const char*>(batch.data()),
                               batch.size() * sizeof(nnuedata::SampleRecord));
                    batch.clear();
                }
                if (done % 1000 == 0 || done == num_games) {
                    std::lock_guard<std::mutex> lk(io_mtx);
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::printf("[Datagen] %d/%d games | %llu samples | %.1fs (%.1f games/s, %.0f pos/s)\n",
                                done, num_games,
                                static_cast<unsigned long long>(total_samples.load()),
                                sec, done / std::max(0.01, sec),
                                total_samples.load() / std::max(0.01, sec));
                    std::fflush(stdout);
                }
            }
            if (!batch.empty()) {
                std::lock_guard<std::mutex> lk(io_mtx);
                fout.write(reinterpret_cast<const char*>(batch.data()),
                           batch.size() * sizeof(nnuedata::SampleRecord));
            }
        });
    }
    for (auto& th : threads) th.join();
    fout.close();

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("DONE: %d games, %llu samples written to %s in %.1fs\n",
                num_games, static_cast<unsigned long long>(total_samples.load()), out_path.c_str(), sec);
    return 0;
}
