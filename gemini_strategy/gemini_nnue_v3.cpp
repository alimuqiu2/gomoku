// gemini_nnue.cpp: Pure-CPU 8-Thread AVX2 Incremental NNUE Freestyle 15x15 Gomoku Engine (C++17)
//
// Built on our proven GeminiApexV2 (Rev 3) core:
//   - Persistent 8-Thread Pool (1:1 physical cores)
//   - 2-Way Set-Associative Cache-Line Shared TT (4M entries, 64 MB, 6-bit generation aging)
//   - Stage-0 Zero-Gen TT-First + Incremental O(M) Move Picker
//   - Dedicated Thread 7: 24-Ply VCF + True df-pn VCT + Zero-Idle Fallback Defensive PVS
//   - Depth-Gated Pure-Strategy Portfolio Consensus
// Upgraded with Strictly D4-Symmetric Incremental GomokuMixNNUE (AVX2/FMA3):
//   - Shared 3,321 mirror-canonical 9-cell pattern embeddings (T_own, T_opp -> 32ch)
//   - O(1) incremental per-cell & global accumulator updates inside make_move/unmake_move
//   - Dual-Head: Critic (80->64->32->1) leaf evaluator + Optional Actor (64->16->1) ordering bias!

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace gemininnue {

static constexpr int N = 15;
static constexpr int CELLS = N * N;  // 225
static constexpr int DR[4] = {0, 1, 1, 1};
static constexpr int DC[4] = {1, 0, 1, -1};
static constexpr int MAX_LINES = 96;

static constexpr int INF_SCORE = 10000000;
static constexpr int MATE_SCORE = 5000000;
static constexpr int WIN_SOON_SCORE = 2000000;
static constexpr uint32_t DFPN_INF = 100000000u;

// GomokuMixNNUE-V3-Q16 constants (L1/L2-cache-resident INT16 AVX2, bit-exact with nnue_train_v3.py!)
static constexpr int NNUE_NUM_CANON = 3321;
static constexpr int NNUE_C = 32;
static constexpr int NNUE_THREAT_DIM = 16;
static constexpr int NNUE_IN_DIM = NNUE_C * 4 + NNUE_THREAT_DIM;  // 144 (sum + sq for my & opp + 16 threats)
static constexpr int NNUE_H1 = 64;
static constexpr int NNUE_H2 = 32;
static constexpr int NNUE_POL_H = 16;
static constexpr uint32_t NNUE_MAGIC = 0x474D4E33u;  // "GMN3"
static constexpr int16_t Q_SCALE_I16 = 512;

enum PatType : uint8_t {
    PAT_DEAD = 0, PAT_ONE = 1, PAT_BLOCKED_TWO = 2, PAT_OPEN_TWO_WEAK = 3,
    PAT_OPEN_TWO_STRONG = 4, PAT_BLOCKED_THREE = 5, PAT_OPEN_THREE = 6,
    PAT_OPEN_THREE_STRONG = 7, PAT_BLOCKED_FOUR = 8, PAT_OPEN_FOUR = 9, PAT_FIVE = 10
};

enum ThreatCat : uint8_t {
    CAT_NONE = 0, CAT_NORMAL = 1, CAT_OPEN_TWO_FORK = 2, CAT_OPEN_THREE = 3,
    CAT_BLOCKED_FOUR = 4, CAT_DOUBLE_THREE = 5, CAT_FOUR_THREE = 6,
    CAT_OPEN_FOUR = 7, CAT_WIN = 8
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
// Global Precomputed Tables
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

struct LineNeighbors { uint8_t count; uint8_t pos[8]; uint8_t bit[8]; };
static LineNeighbors g_line_nbrs[CELLS][4];

struct Ring2Neighbors { uint8_t count; uint8_t pos[25]; };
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
        if (w[i] == 0) { w[i] = 1; if (has_five_in_9(w)) ++wins; w[i] = 0; }
    }
    return wins;
}
static bool has_unblocked_five_window_9(const uint8_t w[9]) {
    for (int s = 0; s <= 4; ++s) {
        bool ok = true;
        for (int k = 0; k < 5; ++k) if (w[s + k] == 2) { ok = false; break; }
        if (ok) return true;
    }
    return false;
}
static uint8_t classify_window_9(uint8_t w[9]) {
    if (has_five_in_9(w)) return PAT_FIVE;
    int ws = count_win_spots_9(w);
    if (ws >= 2) return PAT_OPEN_FOUR;
    if (ws == 1) return PAT_BLOCKED_FOUR;
    int o4 = 0, f4 = 0;
    for (int i = 0; i < 9; ++i) {
        if (w[i] == 0) {
            w[i] = 1; int s = count_win_spots_9(w);
            if (s >= 2) ++o4;
            if (s >= 1) ++f4;
            w[i] = 0;
        }
    }
    if (o4 >= 2) return PAT_OPEN_THREE_STRONG;
    if (o4 == 1) return PAT_OPEN_THREE;
    if (f4 >= 1) return PAT_BLOCKED_THREE;
    int o3 = 0, b3 = 0;
    for (int i = 0; i < 9; ++i) {
        if (w[i] == 0) {
            w[i] = 1; int so4 = 0, sf = 0;
            for (int j = 0; j < 9; ++j) {
                if (w[j] == 0) {
                    w[j] = 1; int s = count_win_spots_9(w);
                    if (s >= 2) ++so4;
                    if (s >= 1) ++sf;
                    w[j] = 0;
                }
            }
            if (so4 >= 1) ++o3;
            else if (sf >= 1) ++b3;
            w[i] = 0;
        }
    }
    if (o3 >= 2) return PAT_OPEN_TWO_STRONG;
    if (o3 == 1) return PAT_OPEN_TWO_WEAK;
    if (b3 >= 1) return PAT_BLOCKED_TWO;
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
    int r = r0, c = c0, coords[N], len = 0;
    while (r >= 0 && r < N && c >= 0 && c < N) {
        coords[len++] = r * N + c;
        r += DR[d]; c += DC[d];
    }
    if (len < 5) {
        for (int i = 0; i < len; ++i) { g_cell_line[coords[i]][d] = 0; g_cell_bit[coords[i]][d] = 4; }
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

    uint8_t w[9];
    for (int own8 = 0; own8 < 256; ++own8) {
        for (int blk8 = 0; blk8 < 256; ++blk8) {
            int idx = (own8 << 8) | blk8;
            if (own8 & blk8) { g_pat_lut[idx] = PAT_DEAD; g_canon_lut[idx] = 0; continue; }
            w[4] = 1;
            int tern = 0;
            for (int k = 0; k < 4; ++k) {
                uint8_t v = (own8 & (1 << k)) ? 1 : ((blk8 & (1 << k)) ? 2 : 0);
                w[k] = v; tern += v * p3[k];
            }
            for (int k = 0; k < 4; ++k) {
                uint8_t v = (own8 & (1 << (4 + k))) ? 1 : ((blk8 & (1 << (4 + k))) ? 2 : 0);
                w[5 + k] = v; tern += v * p3[4 + k];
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
        for (int nr = std::max(0, r - 2); nr <= std::min(N - 1, r + 2); ++nr)
            for (int nc = std::max(0, c - 2); nc <= std::min(N - 1, c + 2); ++nc)
                r2.pos[r2.count++] = static_cast<uint8_t>(nr * N + nc);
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

static void init_tables() { std::call_once(g_init_flag, init_tables_impl); }

static constexpr int PAT_SCORE[11] = {
    0, 3, 14, 58, 118, 98, 540, 660, 740, 4400, 50000
};

struct CellEval { uint8_t cat; int score; };

static inline CellEval combine_patterns(const uint8_t p[4]) {
    int five = 0, o4 = 0, b4 = 0, o3 = 0, b3 = 0, o2 = 0, score = 0;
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
// L1/L2-Cache-Resident INT16 AVX2 NNUE Weights (450 KB total!)
// ---------------------------------------------------------------------------
struct NNUEWeights {
    bool loaded = false;
    float eval_scale = 1200.0f;
    float policy_weight = 0.0f;
    float nnue_blend = 1.0f;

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
        __m256i va = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_load_si256(reinterpret_cast<const __m256i*>(b + i));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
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
        _mm256_load_si256(reinterpret_cast<const __m256i*>(a32))
    );
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(w64 + 16)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(a32 + 16))
    ));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(w64 + 32)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(b32))
    ));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
        _mm256_load_si256(reinterpret_cast<const __m256i*>(w64 + 48)),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(b32 + 16))
    ));
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

static inline void avx2_add_i16_to_i32_32(int32_t* dst32, __m256i v_lo16, __m256i v_hi16) {
    __m128i a0 = _mm256_castsi256_si128(v_lo16);
    __m128i a1 = _mm256_extracti128_si256(v_lo16, 1);
    __m128i a2 = _mm256_castsi256_si128(v_hi16);
    __m128i a3 = _mm256_extracti128_si256(v_hi16, 1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32),
        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32)), _mm256_cvtepi16_epi32(a0)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 8),
        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 8)), _mm256_cvtepi16_epi32(a1)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 16),
        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 16)), _mm256_cvtepi16_epi32(a2)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 24),
        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 24)), _mm256_cvtepi16_epi32(a3)));
}

static inline void avx2_sub_i16_from_i32_32(int32_t* dst32, __m256i v_lo16, __m256i v_hi16) {
    __m128i a0 = _mm256_castsi256_si128(v_lo16);
    __m128i a1 = _mm256_extracti128_si256(v_lo16, 1);
    __m128i a2 = _mm256_castsi256_si128(v_hi16);
    __m128i a3 = _mm256_extracti128_si256(v_hi16, 1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32),
        _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32)), _mm256_cvtepi16_epi32(a0)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 8),
        _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 8)), _mm256_cvtepi16_epi32(a1)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 16),
        _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 16)), _mm256_cvtepi16_epi32(a2)));
    _mm256_store_si256(reinterpret_cast<__m256i*>(dst32 + 24),
        _mm256_sub_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dst32 + 24)), _mm256_cvtepi16_epi32(a3)));
}

// ---------------------------------------------------------------------------
// 2-Way Set-Associative Cache-Line Shared TT (64 MB, 6-bit generation aging)
// ---------------------------------------------------------------------------
enum TTFlag : uint8_t { TT_EMPTY = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

struct SharedTTEntry {
    std::atomic<uint64_t> key_xor;
    std::atomic<uint64_t> data;
};
struct alignas(32) TTBucket { SharedTTEntry slot[2]; };

static inline uint64_t pack_tt(int32_t score, int16_t move, int8_t depth, uint8_t flag, uint8_t gen) {
    uint64_t d = static_cast<uint32_t>(score);
    d |= (static_cast<uint64_t>(static_cast<uint16_t>(move)) << 32);
    d |= (static_cast<uint64_t>(static_cast<uint8_t>(depth)) << 48);
    uint8_t fg = static_cast<uint8_t>((flag & 0x3u) | ((gen & 0x3Fu) << 2));
    d |= (static_cast<uint64_t>(fg) << 56);
    return d;
}
static inline void unpack_tt(uint64_t d, int32_t& score, int16_t& move, int8_t& depth, uint8_t& flag) {
    score = static_cast<int32_t>(d & 0xFFFFFFFFULL);
    move = static_cast<int16_t>((d >> 32) & 0xFFFFULL);
    depth = static_cast<int8_t>((d >> 48) & 0xFFULL);
    flag = static_cast<uint8_t>((d >> 56) & 0x3ULL);
}

static constexpr int TT_BUCKET_BITS = 21;
static constexpr int TT_BUCKETS = 1 << TT_BUCKET_BITS;
static constexpr int TT_BUCKET_MASK = TT_BUCKETS - 1;
static constexpr int VCF_TT_SIZE = 1 << 18;
static constexpr int VCF_TT_MASK = VCF_TT_SIZE - 1;
static constexpr int DFPN_TT_SIZE = 1 << 18;
static constexpr int DFPN_TT_MASK = DFPN_TT_SIZE - 1;

struct VCFEntry { uint64_t key; int16_t move; int8_t depth; uint8_t result; };
struct DFPNEntry { uint64_t key; uint32_t pn; uint32_t dn; int16_t best_move; uint16_t gen; };

struct SharedTables {
    std::vector<TTBucket> tt;
    std::atomic<uint8_t> cur_gen{1};
    SharedTables() : tt(TT_BUCKETS) { clear(); }
    void clear() {
        for (int i = 0; i < TT_BUCKETS; ++i)
            for (int s = 0; s < 2; ++s) {
                tt[i].slot[s].key_xor.store(0, std::memory_order_relaxed);
                tt[i].slot[s].data.store(0, std::memory_order_relaxed);
            }
        cur_gen.store(1, std::memory_order_relaxed);
    }
    void new_search() {
        uint8_t g = static_cast<uint8_t>((cur_gen.load(std::memory_order_relaxed) + 1) & 0x3Fu);
        if (g == 0) g = 1;
        cur_gen.store(g, std::memory_order_relaxed);
    }
    inline bool probe(uint64_t key, int32_t& score, int16_t& move, int8_t& depth, uint8_t& flag) const {
        const TTBucket& b = tt[key & TT_BUCKET_MASK];
        for (int s = 0; s < 2; ++s) {
            uint64_t d = b.slot[s].data.load(std::memory_order_relaxed);
            uint64_t kx = b.slot[s].key_xor.load(std::memory_order_relaxed);
            if ((kx ^ d) == key) {
                unpack_tt(d, score, move, depth, flag);
                if (flag != TT_EMPTY) return true;
            }
        }
        return false;
    }
    inline void store(uint64_t key, int32_t score, int16_t move, int8_t depth, uint8_t flag) {
        TTBucket& b = tt[key & TT_BUCKET_MASK];
        uint8_t gen = cur_gen.load(std::memory_order_relaxed);
        uint64_t new_d = pack_tt(score, move, depth, flag, gen);

        uint64_t d0 = b.slot[0].data.load(std::memory_order_relaxed);
        uint64_t kx0 = b.slot[0].key_xor.load(std::memory_order_relaxed);
        uint8_t f0 = static_cast<uint8_t>((d0 >> 56) & 0x3ULL);
        uint8_t g0 = static_cast<uint8_t>((d0 >> 58) & 0x3FULL);
        int8_t dep0 = static_cast<int8_t>((d0 >> 48) & 0xFFULL);

        if ((kx0 ^ d0) == key) {
            if (dep0 > depth && f0 == TT_EXACT && g0 == gen) return;
            if (dep0 > depth + 1 && g0 == gen) return;
            b.slot[0].data.store(new_d, std::memory_order_relaxed);
            b.slot[0].key_xor.store(key ^ new_d, std::memory_order_relaxed);
            return;
        }
        if (f0 == TT_EMPTY || g0 != gen || depth >= dep0) {
            if (f0 != TT_EMPTY) {
                b.slot[1].data.store(d0, std::memory_order_relaxed);
                b.slot[1].key_xor.store(kx0, std::memory_order_relaxed);
            }
            b.slot[0].data.store(new_d, std::memory_order_relaxed);
            b.slot[0].key_xor.store(key ^ new_d, std::memory_order_relaxed);
            return;
        }
        uint64_t d1 = b.slot[1].data.load(std::memory_order_relaxed);
        uint64_t kx1 = b.slot[1].key_xor.load(std::memory_order_relaxed);
        if ((kx1 ^ d1) == key) {
            int8_t dep1 = static_cast<int8_t>((d1 >> 48) & 0xFFULL);
            uint8_t f1 = static_cast<uint8_t>((d1 >> 56) & 0x3ULL);
            if (dep1 > depth && f1 == TT_EXACT) return;
        }
        b.slot[1].data.store(new_d, std::memory_order_relaxed);
        b.slot[1].key_xor.store(key ^ new_d, std::memory_order_relaxed);
    }
};

enum WorkerRole : uint8_t {
    ROLE_ANCHOR = 0, ROLE_WIDE = 1, ROLE_DEEP = 2,
    ROLE_DEFENSIVE = 3, ROLE_DIVERSE = 4, ROLE_DFPN = 5
};

struct WorkerResult {
    int best_move = -1;
    int best_score = -INF_SCORE;
    int completed_depth = 0;
    int nodes = 0;
    int tt_fast_cutoffs = 0;
    bool used_cf = false;
};

struct ScoredMove { int pos; int score; };

// ---------------------------------------------------------------------------
// Per-Thread Search Worker with AVX2 Incremental GomokuMixNNUE
// ---------------------------------------------------------------------------
class NNUEWorker {
public:
    NNUEWorker(SharedTables* shared, const NNUEWeights* nnue,
               std::atomic<bool>* stop_flag, std::atomic<int>* proven_mate_move,
               std::atomic<int>* proven_mate_kind, int worker_id, WorkerRole role)
        : shared_(shared), nnue_(nnue), stop_flag_(stop_flag),
          proven_mate_move_(proven_mate_move), proven_mate_kind_(proven_mate_kind),
          worker_id_(worker_id), role_(role),
          vcf_tt_(VCF_TT_SIZE), dfpn_tt_(role == ROLE_DFPN ? DFPN_TT_SIZE : 1) {
        clear_local();
        reset_board();
    }

    void clear_local() {
        std::memset(vcf_tt_.data(), 0, vcf_tt_.size() * sizeof(VCFEntry));
        std::memset(dfpn_tt_.data(), 0, dfpn_tt_.size() * sizeof(DFPNEntry));
        dfpn_gen_ = 1;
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

    // Exported helper for Python bit-exact parity & incremental-update verification!
    float eval_nnue_raw(int side, float* out_pol_225) const {
        if (!nnue_ || !nnue_->loaded) return 0.0f;
        const int opp = side ^ 1;
        if (out_pol_225) {
            for (int pos = 0; pos < CELLS; ++pos) {
                if (cell_active_[pos]) out_pol_225[pos] = eval_cell_policy(side, pos);
                else out_pol_225[pos] = -1e9f;
            }
        }
        return eval_nnue_logit(side, opp);
    }

    // Verify incremental make/unmake matches fresh load_board to < 1e-5
    float verify_incremental_parity(const int8_t* b, int side) {
        load_board(b);
        float base = eval_nnue_logit(side, side ^ 1);
        // Play & undo 3 empty moves
        int played[3], n_p = 0;
        near_bb_.for_each_bit([&](int i) { if (n_p < 3) played[n_p++] = i; });
        for (int i = 0; i < n_p; ++i) make_move(played[i], (side + i) & 1);
        for (int i = n_p - 1; i >= 0; --i) unmake_move(played[i], (side + i) & 1);
        float after = eval_nnue_logit(side, side ^ 1);
        return std::fabs(base - after);
    }

    int quick_root_check(int side, int& out_score) {
        if (stone_count_ == 0) { out_score = 0; return (N / 2) * N + (N / 2); }
        if (stone_count_ == 1) {
            int first_pos = occ_bb_.first_bit();
            int r = first_pos / N, c = first_pos % N;
            int dr = (r <= N / 2) ? 1 : -1;
            int dc = (c <= N / 2) ? 1 : -1;
            if (r == N / 2 && c == N / 2) { dr = -1; dc = -1; }
            int nr = r + dr, nc = c + dc;
            if (nr >= 0 && nr < N && nc >= 0 && nc < N && board_[nr * N + nc] == -1) {
                out_score = 0; return nr * N + nc;
            }
        }
        const int opp = side ^ 1;
        if (cat_count_[side][CAT_WIN] > 0) { out_score = MATE_SCORE; return cat_bb_[side][CAT_WIN].first_bit(); }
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

    // Dedicated Thread 7: 24-Ply VCF + True df-pn VCT (does NOT need NNUE updates during VCF/df-pn!)
    void run_dfpn_threat_solver(int side, int time_limit_ms) {
        nodes_ = 0;
        nnue_suspended_ = true;  // HUGE speed win: zero NNUE overhead during exact VCF/df-pn!
        start_time_ = std::chrono::steady_clock::now();
        time_limit_ms_ = std::max(1, time_limit_ms);
        const int opp = side ^ 1;

        if (cat_count_[side][CAT_WIN] > 0 || cat_count_[opp][CAT_WIN] > 0 ||
            cat_count_[side][CAT_OPEN_FOUR] > 0) {
            nnue_suspended_ = false;
            return;
        }
        {
            int vcf_move = -1, vcf_budget = 80000;
            if (!is_stopped() && vcf_search(side, 0, 24, vcf_move, vcf_budget) && vcf_move >= 0) {
                proven_mate_move_->store(vcf_move, std::memory_order_relaxed);
                proven_mate_kind_->store(1, std::memory_order_relaxed);
                stop_flag_->store(true, std::memory_order_relaxed);
                nnue_suspended_ = false;
                return;
            }
        }
        if (!is_stopped() && cat_count_[opp][CAT_OPEN_FOUR] == 0 &&
            (cat_count_[side][CAT_OPEN_THREE] > 0 || cat_count_[side][CAT_DOUBLE_THREE] > 0 ||
             cat_count_[side][CAT_FOUR_THREE] > 0 || cat_count_[side][CAT_BLOCKED_FOUR] > 0)) {
            if (++dfpn_gen_ == 0) {
                std::memset(dfpn_tt_.data(), 0, dfpn_tt_.size() * sizeof(DFPNEntry));
                dfpn_gen_ = 1;
            }
            dfpn_nodes_ = 0;
            dfpn_max_nodes_ = (time_limit_ms >= 150) ? 120000 : 35000;
            dfpn_att_ = side;
            int max_ply = (time_limit_ms >= 150) ? 12 : 10;
            uint32_t pn = 1, dn = 1;
            int best_mv = -1;
            dfpn_mid(true, 0, max_ply, DFPN_INF - 1, DFPN_INF - 1, pn, dn, best_mv);
            if (!stop_flag_->load(std::memory_order_relaxed) && pn == 0 && best_mv >= 0) {
                proven_mate_move_->store(best_mv, std::memory_order_relaxed);
                proven_mate_kind_->store(2, std::memory_order_relaxed);
                stop_flag_->store(true, std::memory_order_relaxed);
            }
        }
        nnue_suspended_ = false;
    }

    WorkerResult run_pvs(int side, int time_limit_ms, int max_depth_limit, int last_move) {
        WorkerResult res;
        nodes_ = 0;
        tt_fast_cutoffs_ = 0;
        nnue_suspended_ = false;
        start_time_ = std::chrono::steady_clock::now();
        time_limit_ms_ = std::max(1, time_limit_ms);
        is_main_ = (worker_id_ == 0);

        ScoredMove root_buf[CELLS];
        int num_moves = generate_root_moves(side, root_buf, last_move);
        if (num_moves == 0) return res;
        if (num_moves == 1) {
            res.best_move = root_buf[0].pos; res.best_score = 0; res.completed_depth = 1; return res;
        }

        int moves[CELLS];
        for (int i = 0; i < num_moves; ++i) moves[i] = root_buf[i].pos;

        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < CELLS; ++i) history_[c][i] >>= 2;
        std::memset(killers_, -1, sizeof(killers_));

        if (role_ == ROLE_DIVERSE && num_moves >= 4) {
            int swap_idx = 1 + ((worker_id_ + stone_count_) % std::min(5, num_moves - 1));
            std::swap(moves[0], moves[swap_idx]);
        } else if (role_ == ROLE_WIDE && worker_id_ >= 3 && num_moves >= 3) {
            int swap_idx = 1 + (worker_id_ % std::min(3, num_moves - 1));
            std::swap(moves[0], moves[swap_idx]);
        }

        int best_move = moves[0], best_score = 0, prev_best_move = -1;
        bool pv_changed = false;
        int max_d = std::max(1, std::min(max_depth_limit, 16));
        int start_d = (role_ == ROLE_DEEP) ? 2 : 1;

        for (int depth = start_d; depth <= max_d; ++depth) {
            if (is_stopped()) break;

            int iter_nodes[CELLS];
            std::memset(iter_nodes, 0, num_moves * sizeof(int));
            int iter_best_move = best_move;
            int iter_score = 0;

            if (depth >= 4 && std::abs(best_score) < WIN_SOON_SCORE / 2) {
                int delta = (role_ == ROLE_WIDE) ? 450 : 320;
                int alpha = best_score - delta;
                int beta = best_score + delta;
                iter_score = search_root(side, depth, alpha, beta, moves, num_moves, iter_best_move, iter_nodes);
                if (!is_stopped() && (iter_score <= alpha || iter_score >= beta)) {
                    iter_score = search_root(side, depth, -INF_SCORE, INF_SCORE, moves, num_moves, iter_best_move, iter_nodes);
                }
            } else {
                iter_score = search_root(side, depth, -INF_SCORE, INF_SCORE, moves, num_moves, iter_best_move, iter_nodes);
            }

            if (!is_stopped()) {
                pv_changed = (prev_best_move >= 0 && iter_best_move != prev_best_move);
                prev_best_move = iter_best_move;
                best_move = iter_best_move;
                best_score = iter_score;
                res.best_move = best_move;
                res.best_score = best_score;
                res.completed_depth = depth;

                int best_idx = 0;
                for (int i = 0; i < num_moves; ++i) if (moves[i] == best_move) { best_idx = i; break; }
                if (best_idx > 0) {
                    int bm = moves[best_idx], bn = iter_nodes[best_idx];
                    std::memmove(&moves[1], &moves[0], best_idx * sizeof(int));
                    std::memmove(&iter_nodes[1], &iter_nodes[0], best_idx * sizeof(int));
                    moves[0] = bm; iter_nodes[0] = bn;
                }
                if (depth >= 3 && num_moves >= 3) {
                    int hard_i = 1, max_n = iter_nodes[1];
                    for (int i = 2; i < num_moves; ++i) if (iter_nodes[i] > max_n) { max_n = iter_nodes[i]; hard_i = i; }
                    if (hard_i > 1 && max_n >= 64) {
                        int hm = moves[hard_i];
                        std::memmove(&moves[2], &moves[1], (hard_i - 1) * sizeof(int));
                        moves[1] = hm;
                    }
                }
                if (best_score >= MATE_SCORE - 100) {
                    if (is_main_) stop_flag_->store(true, std::memory_order_relaxed);
                    break;
                }
                if (best_score <= -MATE_SCORE + 100 && depth >= 4) break;
            } else {
                if (res.completed_depth == 0) { res.best_move = iter_best_move; res.best_score = iter_score; }
                break;
            }

            int stop_pct = pv_changed ? 86 : 75;
            if (is_main_ && elapsed_ms() * 100 >= time_limit_ms_ * stop_pct && depth >= 4) break;
        }

        if (is_main_ && res.best_score <= -MATE_SCORE + 1000 && num_moves >= 2 &&
            proven_mate_move_->load(std::memory_order_relaxed) < 0) {
            int cf_best = select_counterfactual_defense(side, moves, std::min(num_moves, 6));
            if (cf_best >= 0) { res.best_move = cf_best; res.used_cf = true; }
        }

        res.nodes = nodes_;
        res.tt_fast_cutoffs = tt_fast_cutoffs_;
        return res;
    }

private:
    SharedTables* shared_;
    const NNUEWeights* nnue_;
    std::atomic<bool>* stop_flag_;
    std::atomic<int>* proven_mate_move_;
    std::atomic<int>* proven_mate_kind_;
    int worker_id_;
    WorkerRole role_;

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

    // Incremental L1-Cache-Resident INT16 NNUE-V3 State (28.8 KB cell_feat!)
    alignas(32) int16_t cell_feat_[2][CELLS][NNUE_C];
    alignas(32) int32_t acc_sum_[2][NNUE_C];
    alignas(32) int32_t acc_sq_[2][NNUE_C];
    uint8_t cell_active_[CELLS];
    bool nnue_suspended_ = false;

    std::vector<VCFEntry> vcf_tt_;
    std::vector<DFPNEntry> dfpn_tt_;
    uint16_t dfpn_gen_ = 1;
    int dfpn_nodes_ = 0;
    int dfpn_max_nodes_ = 35000;
    int dfpn_att_ = 0;

    int32_t history_[2][CELLS];
    int16_t killers_[32][2];
    int16_t countermove_[2][CELLS];

    int nodes_ = 0;
    int tt_fast_cutoffs_ = 0;
    bool is_main_ = false;
    int time_limit_ms_ = 50;
    std::chrono::steady_clock::time_point start_time_;

    inline int elapsed_ms() const {
        return static_cast<int>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start_time_
            ).count()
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

    inline bool nnue_on() const { return !nnue_suspended_ && nnue_ && nnue_->loaded; }

    inline void recompute_cell_canon(int pos) {
        for (int col = 0; col < 2; ++col) {
            for (int d = 0; d < 4; ++d) {
                uint8_t lid = g_cell_line[pos][d];
                if (lid == 0) { canon_[col][pos][d] = 0; continue; }
                uint8_t bit = g_cell_bit[pos][d];
                uint32_t o = line_bits_[lid][col];
                uint32_t x = line_bits_[lid][col ^ 1] | g_wall_bits[lid];
                int idx = ((((o >> (bit - 4)) & 0xFu) | (((o >> (bit + 1)) & 0xFu) << 4)) << 8) |
                          (((x >> (bit - 4)) & 0xFu) | (((x >> (bit + 1)) & 0xFu) << 4));
                canon_[col][pos][d] = g_canon_lut[idx];
            }
        }
    }

    inline void compute_nnue_cell_regs(int pos, __m256i& b0, __m256i& b1, __m256i& w0, __m256i& w1) const {
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vmax = _mm256_set1_epi16(Q_SCALE_I16);
        const uint16_t* cb = canon_[0][pos];
        const uint16_t* cw = canon_[1][pos];

        b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(nnue_->b_cell));
        b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(nnue_->b_cell + 16));
        w0 = b0;
        w1 = b1;

        for (int d = 0; d < 4; ++d) {
            const int16_t* ob = nnue_->T_own[cb[d]];
            const int16_t* xb = nnue_->T_opp[cw[d]];
            const int16_t* ow = nnue_->T_own[cw[d]];
            const int16_t* xw = nnue_->T_opp[cb[d]];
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
        __m256i s = _mm256_srli_epi16(v, 2);  // [0..128]
        return _mm256_mullo_epi16(s, s);      // [0..16384]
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
        avx2_add_i16_to_i32_32(acc_sq_[0],
            _mm256_sub_epi16(sq_q128(b0), sq_q128(ob0)),
            _mm256_sub_epi16(sq_q128(b1), sq_q128(ob1)));
        avx2_add_i16_to_i32_32(acc_sq_[1],
            _mm256_sub_epi16(sq_q128(w0), sq_q128(ow0)),
            _mm256_sub_epi16(sq_q128(w1), sq_q128(ow1)));
    }

    inline float eval_nnue_logit(int side, int opp) const {
        // Pack 144 inputs to int16 @ scale 256 (0..1024+)
        alignas(32) int16_t inp_q[NNUE_IN_DIM];
        // acc_sum is @ 512, needs /16 then *256 => *256 / 8192 = >> 5!
        // acc_sq  is @ 16384, needs /8 then *256 => *256 / 131072 = >> 9!
        for (int k = 0; k < NNUE_C; ++k) {
            int32_t s_my = acc_sum_[side][k] >> 5;
            int32_t q_my = acc_sq_[side][k] >> 9;
            int32_t s_op = acc_sum_[opp][k] >> 5;
            int32_t q_op = acc_sq_[opp][k] >> 9;
            inp_q[k] = static_cast<int16_t>(std::min<int32_t>(16000, s_my));
            inp_q[NNUE_C + k] = static_cast<int16_t>(std::min<int32_t>(16000, q_my));
            inp_q[NNUE_C * 2 + k] = static_cast<int16_t>(std::min<int32_t>(16000, s_op));
            inp_q[NNUE_C * 3 + k] = static_cast<int16_t>(std::min<int32_t>(16000, q_op));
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
            if (v > 0.0f) {
                if (v > 4.0f) v = 4.0f;
                logit += nnue_->W3[i] * v;
            }
        }
        return logit;
    }

    inline float eval_cell_policy(int side, int pos) const {
        const int opp = side ^ 1;
        const int16_t* f_my = cell_feat_[side][pos];
        const int16_t* f_op = cell_feat_[opp][pos];
        constexpr float inv_qp = 1.0f / (512.0f * 512.0f);
        float out = nnue_->bp2;
        for (int i = 0; i < NNUE_POL_H; ++i) {
            float v = static_cast<float>(avx2_dot_i16_pair32(nnue_->Wp1[i], f_my, f_op)) * inv_qp + nnue_->bp1[i];
            if (v > 0.0f) {
                if (v > 4.0f) v = 4.0f;
                out += nnue_->Wp2[i] * v;
            }
        }
        return out;
    }

    void reset_board() {
        std::memset(board_, -1, sizeof(board_));
        std::memset(line_bits_, 0, sizeof(line_bits_));
        std::memset(neighbor_cnt_, 0, sizeof(neighbor_cnt_));
        occ_bb_.clear(); near_bb_.clear();
        for (int c = 0; c < 2; ++c) for (int k = 0; k < 9; ++k) cat_bb_[c][k].clear();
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
        hash_ = 0; stone_count_ = 0;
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

    inline void eval_line_bit(uint8_t lid, uint8_t bit, int color, uint8_t& out_p, uint16_t& out_c) const {
        if (lid == 0) { out_p = PAT_DEAD; out_c = 0; return; }
        uint32_t o = line_bits_[lid][color];
        uint32_t x = line_bits_[lid][color ^ 1] | g_wall_bits[lid];
        int idx = ((((o >> (bit - 4)) & 0xFu) | (((o >> (bit + 1)) & 0xFu) << 4)) << 8) |
                  (((x >> (bit - 4)) & 0xFu) | (((x >> (bit + 1)) & 0xFu) << 4));
        out_p = g_pat_lut[idx];
        out_c = g_canon_lut[idx];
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

    void recompute_all_patterns() {
        std::memset(cat_count_, 0, sizeof(cat_count_));
        for (int c = 0; c < 2; ++c) for (int k = 0; k < 9; ++k) cat_bb_[c][k].clear();
        total_score_[0] = total_score_[1] = 0;
        std::memset(acc_sum_, 0, sizeof(acc_sum_));
        std::memset(acc_sq_, 0, sizeof(acc_sq_));
        std::memset(cell_active_, 0, sizeof(cell_active_));

        for (int pos = 0; pos < CELLS; ++pos) {
            if (board_[pos] != -1) {
                cat_[0][pos] = cat_[1][pos] = CAT_NONE;
                cell_score_[0][pos] = cell_score_[1][pos] = 0;
                continue;
            }
            for (int color = 0; color < 2; ++color) {
                for (int d = 0; d < 4; ++d) {
                    eval_line_bit(g_cell_line[pos][d], g_cell_bit[pos][d], color,
                                  pat_[color][pos][d], canon_[color][pos][d]);
                }
                CellEval ce = combine_patterns(pat_[color][pos]);
                cat_[color][pos] = ce.cat;
                cell_score_[color][pos] = ce.score;
                ++cat_count_[color][ce.cat];
                cat_bb_[color][ce.cat].set(pos);
                total_score_[color] += ce.score;
            }
            if (nnue_ && nnue_->loaded && neighbor_cnt_[pos] > 0) {
                cell_active_[pos] = 1;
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
        }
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
        const bool use_nnue = nnue_on();
        const Ring2Neighbors& r2 = g_ring2[pos];
        for (uint8_t i = 0; i < r2.count; ++i) {
            uint8_t np = r2.pos[i];
            if (++neighbor_cnt_[np] == 1 && board_[np] == -1) {
                near_bb_.set(np);
                if (use_nnue) activate_nnue_cell(np);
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
        const bool use_nnue = nnue_on();
        const Ring2Neighbors& r2 = g_ring2[pos];
        for (uint8_t i = 0; i < r2.count; ++i) {
            uint8_t np = r2.pos[i];
            if (--neighbor_cnt_[np] == 0) {
                near_bb_.reset(np);
                if (use_nnue) deactivate_nnue_cell(np);
            }
        }
        if (neighbor_cnt_[pos] > 0) near_bb_.set(pos);
        for (int col = 0; col < 2; ++col) {
            for (int d = 0; d < 4; ++d) {
                eval_line_bit(g_cell_line[pos][d], g_cell_bit[pos][d], col,
                              pat_[col][pos][d], canon_[col][pos][d]);
            }
            CellEval ce = combine_patterns(pat_[col][pos]);
            cat_[col][pos] = ce.cat;
            cell_score_[col][pos] = ce.score;
            ++cat_count_[col][ce.cat];
            cat_bb_[col][ce.cat].set(pos);
            total_score_[col] += ce.score;
        }
        if (use_nnue && neighbor_cnt_[pos] > 0) activate_nnue_cell(pos);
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
    // VCF & True df-pn VCT (Identical 100%-sound solver from ApexV2 Rev 3!)
    // -----------------------------------------------------------------------
    bool vcf_search(int att, int depth, int max_depth, int& out_move, int& node_budget) {
        if (node_budget <= 0 || stop_flag_->load(std::memory_order_relaxed)) return false;
        --node_budget;
        const int def = att ^ 1;
        if (cat_count_[att][CAT_WIN] > 0) { out_move = cat_bb_[att][CAT_WIN].first_bit(); return true; }
        if (depth >= max_depth || cat_count_[def][CAT_WIN] >= 2) return false;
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
        int lim = std::min(nc, depth == 0 ? 18 : 10);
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

    inline void dfpn_lookup(uint64_t key, uint32_t& pn, uint32_t& dn, int& bm) const {
        const DFPNEntry& e = dfpn_tt_[key & DFPN_TT_MASK];
        if (e.key == key && e.gen == dfpn_gen_) { pn = e.pn; dn = e.dn; bm = e.best_move; }
        else { pn = 1; dn = 1; bm = -1; }
    }
    inline void dfpn_store(uint64_t key, uint32_t pn, uint32_t dn, int bm) {
        DFPNEntry& e = dfpn_tt_[key & DFPN_TT_MASK];
        e.key = key; e.pn = pn; e.dn = dn; e.best_move = static_cast<int16_t>(bm); e.gen = dfpn_gen_;
    }
    static inline uint32_t sat_add(uint32_t a, uint32_t b) {
        if (a >= DFPN_INF || b >= DFPN_INF) return DFPN_INF;
        uint32_t s = a + b;
        return (s >= DFPN_INF) ? DFPN_INF : s;
    }

    int dfpn_gen_moves(bool is_or, int* out_moves) const {
        const int att = dfpn_att_, def = att ^ 1;
        if (is_or) {
            if (cat_count_[def][CAT_WIN] == 1) {
                int b = cat_bb_[def][CAT_WIN].first_bit();
                if (cat_[att][b] >= CAT_BLOCKED_FOUR) { out_moves[0] = b; return 1; }
                return 0;
            }
            bool four_only = (cat_count_[def][CAT_OPEN_FOUR] > 0);
            int min_cat = four_only ? CAT_BLOCKED_FOUR : CAT_OPEN_THREE;
            ScoredMove buf[32]; int cnt = 0;
            for (int c = CAT_FOUR_THREE; c >= min_cat; --c) {
                cat_bb_[att][c].for_each_bit([&](int i) {
                    if (cnt < 32) buf[cnt++] = {i, cell_score_[att][i] + c * 10000};
                });
            }
            int keep = std::min(cnt, 14);
            if (keep < cnt)
                std::partial_sort(buf, buf + keep, buf + cnt, [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
            else
                std::sort(buf, buf + cnt, [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
            for (int i = 0; i < keep; ++i) out_moves[i] = buf[i].pos;
            return keep;
        } else {
            if (cat_count_[att][CAT_WIN] == 1) { out_moves[0] = cat_bb_[att][CAT_WIN].first_bit(); return 1; }
            if (cat_count_[att][CAT_OPEN_FOUR] > 0) {
                BitBoard dbb; dbb.clear();
                dbb.or_with(cat_bb_[def][CAT_BLOCKED_FOUR]);
                dbb.or_with(cat_bb_[def][CAT_FOUR_THREE]);
                cat_bb_[att][CAT_OPEN_FOUR].for_each_bit([&](int j) {
                    dbb.set(j);
                    for (int d = 0; d < 4; ++d) {
                        if (pat_[att][j][d] >= PAT_OPEN_FOUR || pat_[att][j][d] == PAT_BLOCKED_FOUR) {
                            const LineNeighbors& ln = g_line_nbrs[j][d];
                            for (uint8_t k = 0; k < ln.count; ++k) if (board_[ln.pos[k]] == -1) dbb.set(ln.pos[k]);
                        }
                    }
                });
                int cnt = 0; bool overflow = false;
                dbb.for_each_bit([&](int j) { if (cnt < 32) out_moves[cnt++] = j; else overflow = true; });
                return overflow ? -1 : cnt;
            }
            return 0;
        }
    }

    void dfpn_mid(bool is_or, int ply, int max_ply, uint32_t th_phi, uint32_t th_delta,
                  uint32_t& out_pn, uint32_t& out_dn, int& out_best) {
        ++dfpn_nodes_;
        if (dfpn_nodes_ >= dfpn_max_nodes_ || stop_flag_->load(std::memory_order_relaxed)) {
            out_pn = 1; out_dn = 1; return;
        }
        const int att = dfpn_att_, def = att ^ 1, side = is_or ? att : def;
        uint64_t key = hash_ ^ (side ? g_zobrist_side : 0ULL) ^ (static_cast<uint64_t>(ply) * 0x9e3779b97f4a7c15ULL);

        if (is_or) {
            if (cat_count_[att][CAT_WIN] > 0) { out_pn = 0; out_dn = DFPN_INF; out_best = cat_bb_[att][CAT_WIN].first_bit(); dfpn_store(key, out_pn, out_dn, out_best); return; }
            if (cat_count_[def][CAT_WIN] >= 2) { out_pn = DFPN_INF; out_dn = 0; dfpn_store(key, out_pn, out_dn, -1); return; }
            if (cat_count_[def][CAT_WIN] == 0 && cat_count_[att][CAT_OPEN_FOUR] > 0) { out_pn = 0; out_dn = DFPN_INF; out_best = cat_bb_[att][CAT_OPEN_FOUR].first_bit(); dfpn_store(key, out_pn, out_dn, out_best); return; }
            if (ply >= max_ply) {
                int vm = -1, vb = 250;
                if (vcf_search(att, 0, 10, vm, vb)) { out_pn = 0; out_dn = DFPN_INF; out_best = vm; }
                else { out_pn = DFPN_INF; out_dn = 0; }
                dfpn_store(key, out_pn, out_dn, out_best); return;
            }
        } else {
            if (cat_count_[def][CAT_WIN] > 0) { out_pn = DFPN_INF; out_dn = 0; dfpn_store(key, out_pn, out_dn, -1); return; }
            if (cat_count_[att][CAT_WIN] >= 2) { out_pn = 0; out_dn = DFPN_INF; dfpn_store(key, out_pn, out_dn, -1); return; }
            if (cat_count_[att][CAT_WIN] == 0 && cat_count_[def][CAT_OPEN_FOUR] > 0) { out_pn = DFPN_INF; out_dn = 0; dfpn_store(key, out_pn, out_dn, -1); return; }
            if (cat_count_[att][CAT_WIN] == 0 && cat_count_[att][CAT_OPEN_FOUR] == 0) { out_pn = DFPN_INF; out_dn = 0; dfpn_store(key, out_pn, out_dn, -1); return; }
        }

        int moves[32];
        int n_moves = dfpn_gen_moves(is_or, moves);
        if (n_moves < 0) { out_pn = DFPN_INF; out_dn = 0; dfpn_store(key, out_pn, out_dn, -1); return; }
        if (n_moves == 0) {
            if (is_or) { out_pn = DFPN_INF; out_dn = 0; } else { out_pn = 0; out_dn = DFPN_INF; }
            dfpn_store(key, out_pn, out_dn, -1); return;
        }

        while (dfpn_nodes_ < dfpn_max_nodes_ && !stop_flag_->load(std::memory_order_relaxed)) {
            uint32_t min_delta = DFPN_INF, second_delta = DFPN_INF, sum_phi = 0;
            int best_idx = 0;
            for (int i = 0; i < n_moves; ++i) {
                int m = moves[i];
                uint64_t ck = (hash_ ^ g_zobrist[side][m]) ^ ((side ^ 1) ? g_zobrist_side : 0ULL) ^
                              (static_cast<uint64_t>(ply + 1) * 0x9e3779b97f4a7c15ULL);
                uint32_t c_pn, c_dn; int c_bm;
                dfpn_lookup(ck, c_pn, c_dn, c_bm);
                uint32_t c_phi = is_or ? c_dn : c_pn;
                uint32_t c_del = is_or ? c_pn : c_dn;
                sum_phi = sat_add(sum_phi, c_phi);
                if (c_del < min_delta) { second_delta = min_delta; min_delta = c_del; best_idx = i; }
                else if (c_del < second_delta) { second_delta = c_del; }
            }
            if (min_delta >= th_phi || sum_phi >= th_delta) {
                out_pn = is_or ? min_delta : sum_phi;
                out_dn = is_or ? sum_phi : min_delta;
                out_best = moves[best_idx];
                dfpn_store(key, out_pn, out_dn, out_best);
                return;
            }
            int m = moves[best_idx];
            uint64_t ck = (hash_ ^ g_zobrist[side][m]) ^ ((side ^ 1) ? g_zobrist_side : 0ULL) ^
                          (static_cast<uint64_t>(ply + 1) * 0x9e3779b97f4a7c15ULL);
            uint32_t c_pn, c_dn; int c_bm;
            dfpn_lookup(ck, c_pn, c_dn, c_bm);
            uint32_t c_phi = is_or ? c_dn : c_pn;
            uint32_t child_th_phi = (th_delta >= DFPN_INF) ? DFPN_INF : sat_add(th_delta - sum_phi, c_phi);
            uint32_t child_th_delta = std::min(th_phi, sat_add(second_delta, 1u));

            make_move(m, side);
            uint32_t n_pn = 1, n_dn = 1; int dummy_bm = -1;
            dfpn_mid(!is_or, ply + 1, max_ply, child_th_phi, child_th_delta, n_pn, n_dn, dummy_bm);
            unmake_move(m, side);
            if (dfpn_nodes_ >= dfpn_max_nodes_ || stop_flag_->load(std::memory_order_relaxed)) {
                out_pn = 1; out_dn = 1; return;
            }
        }
        out_pn = 1; out_dn = 1;
    }

    int select_counterfactual_defense(int side, const int* root_moves, int count) {
        const int opp = side ^ 1;
        struct CFScore { int move; int depths[4]; int static_v; };
        CFScore results[8];
        int n = std::min(count, 8);
        int extra_budget_ms = std::min(12, time_limit_ms_ / 4);
        auto cf_start = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) {
            int m = root_moves[i];
            results[i].move = m;
            for (int k = 0; k < 4; ++k) results[i].depths[k] = 10;
            make_move(m, side);
            results[i].static_v = -evaluate(opp);
            bool forbidden_opp[CELLS]; std::memset(forbidden_opp, 0, sizeof(forbidden_opp));
            for (int slot = 0; slot < 4; ++slot) {
                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - cf_start).count() >= extra_budget_ms) break;
                int killer = -1;
                int dd = find_shallow_refutation(opp, forbidden_opp, killer);
                if (dd >= 10 || killer < 0) break;
                results[i].depths[slot] = dd; forbidden_opp[killer] = true;
            }
            unmake_move(m, side);
        }
        int best_i = 0;
        for (int i = 1; i < n; ++i) {
            bool better = false;
            for (int k = 0; k < 4; ++k) {
                if (results[i].depths[k] != results[best_i].depths[k]) {
                    better = results[i].depths[k] > results[best_i].depths[k]; break;
                }
                if (k == 3) better = results[i].static_v > results[best_i].static_v;
            }
            if (better) best_i = i;
        }
        return results[best_i].move;
    }

    int find_shallow_refutation(int opp, const bool forbidden[CELLS], int& out_killer) {
        int found = -1;
        cat_bb_[opp][CAT_WIN].for_each_bit([&](int i) { if (found < 0 && !forbidden[i]) found = i; });
        if (found >= 0) { out_killer = found; return 1; }
        const int def = opp ^ 1;
        if (cat_count_[def][CAT_WIN] == 0) {
            cat_bb_[opp][CAT_OPEN_FOUR].for_each_bit([&](int i) { if (found < 0 && !forbidden[i]) found = i; });
            if (found >= 0) { out_killer = found; return 2; }
            BitBoard fbb = cat_bb_[opp][CAT_FOUR_THREE];
            fbb.or_with(cat_bb_[opp][CAT_BLOCKED_FOUR]);
            bool prev_susp = nnue_suspended_;
            nnue_suspended_ = true;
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
            nnue_suspended_ = prev_susp;
            if (found >= 0) { out_killer = found; return 3; }
        }
        return 10;
    }

    // -----------------------------------------------------------------------
    // Static Evaluation: Exact Tactical Overrides + AVX2 Incremental NNUE Critic!
    // -----------------------------------------------------------------------
    inline int evaluate_handcrafted(int side) const {
        const int opp = side ^ 1;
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
            float logit = eval_nnue_logit(side, opp);
            int nn_sc = static_cast<int>(logit * nnue_->eval_scale);
            nn_sc = std::max(-WIN_SOON_SCORE / 2, std::min(WIN_SOON_SCORE / 2, nn_sc));
            if (nnue_->nnue_blend >= 0.999f) return nn_sc;
            int hc_sc = evaluate_handcrafted(side);
            return static_cast<int>(nnue_->nnue_blend * nn_sc + (1.0f - nnue_->nnue_blend) * hc_sc);
        }
        return evaluate_handcrafted(side);
    }

    // -----------------------------------------------------------------------
    // Move Scoring & Lazy On-Demand Selection (with Optional Neural Policy Bias!)
    // -----------------------------------------------------------------------
    inline int score_candidate(int side, int i, int ply, int last_move, int k0, int k1, int cm,
                               bool use_jitter, uint64_t jitter_seed) const {
        const int opp = side ^ 1;
        int my_s = cell_score_[side][i], opp_s = cell_score_[opp][i];
        uint8_t my_c = cat_[side][i], opp_c = cat_[opp][i];

        bool def_order = (role_ == ROLE_DEFENSIVE || role_ == ROLE_DFPN);
        int s = def_order
                    ? ((my_s * 105) / 100 + (opp_s * 135) / 100 + g_center_bonus[i])
                    : ((my_s * 120) / 100 + (opp_s * 115) / 100 + g_center_bonus[i]);

        if (my_c >= CAT_FOUR_THREE) s += 850000;
        else if (opp_c >= CAT_FOUR_THREE) s += (def_order ? 820000 : 700000);
        else if (my_c >= CAT_DOUBLE_THREE) s += 480000;
        else if (opp_c >= CAT_DOUBLE_THREE) s += (def_order ? 520000 : 420000);
        else if (opp_c >= CAT_OPEN_FOUR) s += 560000;
        else if (my_c == CAT_BLOCKED_FOUR) s += 130000;
        else if (my_c == CAT_OPEN_THREE) s += 95000;
        else if (opp_c == CAT_OPEN_THREE) s += (def_order ? 115000 : 88000);
        else if (opp_c == CAT_BLOCKED_FOUR) s += 60000;

        // Optional Neural Actor Policy Bonus (only at shallow plies <= 2 for maximum ROI!)
        if (ply <= 2 && nnue_ && nnue_->loaded && nnue_->policy_weight > 0.0f && cell_active_[i]) {
            float pl = eval_cell_policy(side, i);
            s += static_cast<int>(pl * nnue_->policy_weight);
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

        if (use_jitter && my_c < CAT_OPEN_THREE && opp_c < CAT_OPEN_THREE) {
            uint64_t h = (jitter_seed ^ (static_cast<uint64_t>(i) * 0xbf58476d1ce4e5b9ULL));
            int delta = static_cast<int>(h & 255ULL) - 128;
            s += delta * 26;
        }
        return s;
    }

    int generate_root_moves(int side, ScoredMove* buf, int last_move) const {
        const int opp = side ^ 1;
        BitBoard bb;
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
        } else {
            bb = near_bb_;
        }
        int cnt = 0;
        bool use_jitter = (role_ == ROLE_DIVERSE);
        uint64_t jseed = hash_ ^ (static_cast<uint64_t>(worker_id_) * 0x9e3779b97f4a7c15ULL);
        int cm = (last_move >= 0 && last_move < CELLS) ? countermove_[side][last_move] : -1;
        bb.for_each_bit([&](int i) {
            buf[cnt++] = {i, score_candidate(side, i, 0, last_move, -1, -1, cm, use_jitter, jseed)};
        });
        int limit = (role_ == ROLE_WIDE) ? 32 : ((role_ == ROLE_DEEP) ? 22 : 28);
        int keep = std::min(cnt, limit);
        if (keep < cnt)
            std::partial_sort(buf, buf + keep, buf + cnt, [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
        else
            std::sort(buf, buf + cnt, [](const ScoredMove& a, const ScoredMove& b) { return a.score > b.score; });
        return keep;
    }

    int fill_lazy_moves(int side, ScoredMove* buf, int skip_move, int ply, int last_move,
                        bool urgent_o3_def, int& out_limit) const {
        const int opp = side ^ 1;
        BitBoard bb;
        if (cat_count_[opp][CAT_WIN] > 0) {
            int cnt = 0;
            cat_bb_[opp][CAT_WIN].for_each_bit([&](int i) { if (i != skip_move) buf[cnt++] = {i, 1000000}; });
            out_limit = cnt; return cnt;
        }
        if (urgent_o3_def) {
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
            out_limit = 18;
        } else {
            bb = near_bb_;
            if (role_ == ROLE_WIDE) out_limit = (ply <= 2 ? 22 : (ply <= 4 ? 16 : 12));
            else if (role_ == ROLE_DEEP) out_limit = (ply <= 2 ? 15 : (ply <= 4 ? 11 : 8));
            else out_limit = (ply <= 2 ? 18 : (ply <= 4 ? 14 : 10));
        }
        int k0 = (ply < 32) ? killers_[ply][0] : -1;
        int k1 = (ply < 32) ? killers_[ply][1] : -1;
        int cm = (last_move >= 0 && last_move < CELLS) ? countermove_[side][last_move] : -1;
        bool use_jitter = (role_ == ROLE_DIVERSE);
        uint64_t jseed = hash_ ^ (static_cast<uint64_t>(worker_id_) * 0x9e3779b97f4a7c15ULL);
        int cnt = 0;
        bb.for_each_bit([&](int i) {
            if (i == skip_move) return;
            buf[cnt++] = {i, score_candidate(side, i, ply, last_move, k0, k1, cm, use_jitter, jseed)};
        });
        return cnt;
    }

    static inline int pick_next_move(ScoredMove* buf, int start, int cnt) {
        int best_i = start, best_s = buf[start].score;
        for (int j = start + 1; j < cnt; ++j) if (buf[j].score > best_s) { best_s = buf[j].score; best_i = j; }
        if (best_i != start) std::swap(buf[start], buf[best_i]);
        return buf[start].pos;
    }

    int search_root(int side, int depth, int alpha, int beta,
                    const int* moves, int num_moves, int& best_move, int* out_nodes) {
        int best_score = -INF_SCORE;
        const int opp = side ^ 1;
        for (int i = 0; i < num_moves; ++i) {
            int m = moves[i];
            int before_nodes = nodes_;
            bool forcing = (cat_[side][m] >= CAT_BLOCKED_FOUR);
            make_move(m, side);
            int score;
            if (stone_count_ >= CELLS) score = 0;
            else {
                int nd = depth - 1 + (forcing ? 1 : 0);
                if (i == 0) score = -pvs(opp, nd, -beta, -alpha, 1, m, forcing, true);
                else {
                    score = -pvs(opp, nd, -alpha - 1, -alpha, 1, m, forcing, true);
                    if (!is_stopped() && score > alpha && score < beta)
                        score = -pvs(opp, nd, -beta, -alpha, 1, m, forcing, true);
                }
            }
            unmake_move(m, side);
            if (is_stopped()) return best_score;
            out_nodes[i] += (nodes_ - before_nodes);
            if (score > best_score) {
                best_score = score; best_move = m;
                if (score > alpha) { alpha = score; if (alpha >= beta) break; }
            }
        }
        return best_score;
    }

    inline void record_cutoff(int side, int m, int depth, int ply, int last_move,
                              const int* quiet_tried, int quiet_cnt) {
        if (ply < 32 && killers_[ply][0] != m) { killers_[ply][1] = killers_[ply][0]; killers_[ply][0] = static_cast<int16_t>(m); }
        if (last_move >= 0 && last_move < CELLS) countermove_[side][last_move] = static_cast<int16_t>(m);
        int bonus = depth * depth * 18;
        history_[side][m] = std::min(30000, history_[side][m] + bonus);
        int malus = std::max(8, bonus / 3);
        for (int q = 0; q < quiet_cnt; ++q) history_[side][quiet_tried[q]] = std::max(-15000, history_[side][quiet_tried[q]] - malus);
    }

    int pvs(int side, int depth, int alpha, int beta, int ply, int last_move,
            bool last_was_forcing, bool allow_null) {
        ++nodes_;
        if (is_stopped()) return 0;
        if (stone_count_ >= CELLS) return 0;

        const int opp = side ^ 1;
        if (cat_count_[side][CAT_WIN] > 0) return MATE_SCORE - ply;
        if (cat_count_[opp][CAT_WIN] >= 2) return -MATE_SCORE + ply + 1;
        if (cat_count_[opp][CAT_WIN] == 0 && cat_count_[side][CAT_OPEN_FOUR] > 0) return MATE_SCORE - ply - 2;

        if (ply == 1 && depth >= 1 && cat_count_[opp][CAT_WIN] == 0 &&
            (cat_count_[side][CAT_FOUR_THREE] > 0 || cat_count_[side][CAT_BLOCKED_FOUR] >= 2)) {
            int vcf_m = -1, budget = 500;
            bool prev_s = nnue_suspended_;
            nnue_suspended_ = true;
            bool won = vcf_search(side, 0, 10, vcf_m, budget);
            nnue_suspended_ = prev_s;
            if (won) return MATE_SCORE - ply - 6;
        }

        if (depth <= 0) {
            if (ply <= 4 && cat_count_[opp][CAT_WIN] == 0 && cat_count_[side][CAT_FOUR_THREE] > 0) {
                int vcf_m = -1, budget = 150;
                bool prev_s = nnue_suspended_;
                nnue_suspended_ = true;
                bool won = vcf_search(side, 0, 6, vcf_m, budget);
                nnue_suspended_ = prev_s;
                if (won) return MATE_SCORE - ply - 6;
            }
            return evaluate(side);
        }

        const bool is_pv = (beta - alpha > 1);
        int orig_alpha = alpha;
        uint64_t key = hash_ ^ (side ? g_zobrist_side : 0ULL);

        int32_t tt_sc = 0; int16_t tt_mv = -1; int8_t tt_d = 0; uint8_t tt_f = TT_EMPTY;
        int tt_move = -1;
        if (shared_->probe(key, tt_sc, tt_mv, tt_d, tt_f)) {
            if (tt_mv >= 0 && tt_mv < CELLS && board_[tt_mv] == -1) tt_move = tt_mv;
            if (!is_pv && tt_d >= depth) {
                int sc = tt_sc;
                if (sc > MATE_SCORE - 1000) sc -= ply;
                else if (sc < -MATE_SCORE + 1000) sc += ply;
                if (tt_f == TT_EXACT) return sc;
                if (tt_f == TT_LOWER && sc >= beta) return sc;
                if (tt_f == TT_UPPER && sc <= alpha) return sc;
            }
        }

        bool opp_win_forced = (cat_count_[opp][CAT_WIN] == 1);
        bool urgent_o3_def = (!opp_win_forced && cat_count_[opp][CAT_OPEN_FOUR] > 0);
        bool under_threat = (opp_win_forced || urgent_o3_def ||
                             cat_count_[opp][CAT_FOUR_THREE] > 0 || cat_count_[opp][CAT_DOUBLE_THREE] > 0);

        if (!is_pv && allow_null && depth >= 4 && !under_threat &&
            cat_count_[side][CAT_FOUR_THREE] == 0 && cat_count_[side][CAT_OPEN_THREE] == 0 &&
            cat_count_[opp][CAT_OPEN_THREE] == 0 && std::abs(beta) < WIN_SOON_SCORE / 2) {
            int static_e = evaluate(side);
            if (static_e >= beta + 200) {
                int null_sc = -pvs(opp, depth - 3, -beta, -beta + 1, ply + 1, -1, false, false);
                if (!is_stopped() && null_sc >= beta) return null_sc;
            }
        }

        int best_move = -1, best_score = -INF_SCORE, moves_tried = 0;
        int quiet_tried[32], quiet_cnt = 0;
        int tried_tt_move = -1;

        if (tt_move >= 0 && (!opp_win_forced || cat_[opp][tt_move] == CAT_WIN)) {
            tried_tt_move = tt_move;
            bool forcing = (cat_[side][tt_move] >= CAT_BLOCKED_FOUR);
            bool quiet = !forcing && (cat_[side][tt_move] < CAT_OPEN_THREE) && (cat_[opp][tt_move] < CAT_OPEN_THREE);
            make_move(tt_move, side);
            int ext = 0;
            if (opp_win_forced && ply < 16) ext = 1;
            else if (forcing && !last_was_forcing && ply < 12 && depth <= 2) ext = 1;
            else if (urgent_o3_def && ply < 8 && depth == 1) ext = 1;
            int score = -pvs(opp, depth - 1 + ext, -beta, -alpha, ply + 1, tt_move, forcing, true);
            unmake_move(tt_move, side);
            if (is_stopped()) return 0;

            best_move = tt_move; best_score = score; moves_tried = 1;
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) {
                    ++tt_fast_cutoffs_;
                    record_cutoff(side, tt_move, depth, ply, last_move, quiet_tried, 0);
                    int store_sc = best_score;
                    if (store_sc > MATE_SCORE - 1000) store_sc += ply;
                    else if (store_sc < -MATE_SCORE + 1000) store_sc -= ply;
                    shared_->store(key, store_sc, static_cast<int16_t>(best_move), static_cast<int8_t>(depth), TT_LOWER);
                    return best_score;
                }
            }
            if (quiet) quiet_tried[quiet_cnt++] = tt_move;
            if (opp_win_forced) {
                int store_sc = best_score;
                if (store_sc > MATE_SCORE - 1000) store_sc += ply;
                else if (store_sc < -MATE_SCORE + 1000) store_sc -= ply;
                shared_->store(key, store_sc, static_cast<int16_t>(best_move), static_cast<int8_t>(depth),
                               (best_score <= orig_alpha) ? TT_UPPER : TT_EXACT);
                return best_score;
            }
        }

        ScoredMove buf[CELLS];
        int limit = 16;
        int cnt = fill_lazy_moves(side, buf, tried_tt_move, ply, last_move, urgent_o3_def, limit);
        if (cnt == 0) return (moves_tried > 0) ? best_score : 0;

        int max_to_try = std::min(cnt, std::max(1, limit - moves_tried));
        bool single_forced = (opp_win_forced && cnt == 1 && moves_tried == 0);
        int lmr_start = (role_ == ROLE_WIDE) ? 10 : ((role_ == ROLE_DEEP) ? 4 : 5);

        for (int idx = 0; idx < max_to_try; ++idx) {
            int m = pick_next_move(buf, idx, cnt);
            int move_order_i = moves_tried++;
            bool forcing = (cat_[side][m] >= CAT_BLOCKED_FOUR);
            bool quiet = !forcing && (cat_[side][m] < CAT_OPEN_THREE) && (cat_[opp][m] < CAT_OPEN_THREE);
            make_move(m, side);
            int ext = 0;
            if (single_forced && ply < 16) ext = 1;
            else if (forcing && !last_was_forcing && ply < 12 && depth <= 2) ext = 1;
            else if (urgent_o3_def && move_order_i == 0 && ply < 8 && depth == 1) ext = 1;

            int new_depth = depth - 1 + ext, score;
            if (move_order_i == 0) {
                score = -pvs(opp, new_depth, -beta, -alpha, ply + 1, m, forcing, true);
            } else {
                int red = (depth >= 3 && move_order_i >= lmr_start && !forcing && !single_forced && !urgent_o3_def) ? 1 : 0;
                score = -pvs(opp, new_depth - red, -alpha - 1, -alpha, ply + 1, m, forcing, true);
                if (!is_stopped() && red > 0 && score > alpha)
                    score = -pvs(opp, new_depth, -alpha - 1, -alpha, ply + 1, m, forcing, true);
                if (!is_stopped() && score > alpha && score < beta)
                    score = -pvs(opp, new_depth, -beta, -alpha, ply + 1, m, forcing, true);
            }
            unmake_move(m, side);
            if (is_stopped()) return 0;

            if (score > best_score) {
                best_score = score; best_move = m;
                if (score > alpha) {
                    alpha = score;
                    if (alpha >= beta) {
                        record_cutoff(side, m, depth, ply, last_move, quiet_tried, quiet_cnt);
                        break;
                    }
                }
            }
            if (quiet && quiet_cnt < 32) quiet_tried[quiet_cnt++] = m;
        }

        if (!is_stopped()) {
            int store_score = best_score;
            if (store_score > MATE_SCORE - 1000) store_score += ply;
            else if (store_score < -MATE_SCORE + 1000) store_score -= ply;
            uint8_t flag = (best_score <= orig_alpha) ? TT_UPPER : ((best_score >= beta) ? TT_LOWER : TT_EXACT);
            shared_->store(key, store_score, static_cast<int16_t>(best_move), static_cast<int8_t>(depth), flag);
        }
        return best_score;
    }
};

// ---------------------------------------------------------------------------
// Persistent 8-Thread Pool Coordinator
// ---------------------------------------------------------------------------
class NNUEEngine {
public:
    NNUEEngine(int num_threads, const char* weights_path, float eval_scale, float policy_weight, float nnue_blend) {
        init_tables();
        shared_ = std::make_unique<SharedTables>();
        nnue_ = std::make_unique<NNUEWeights>();
        nnue_->eval_scale = eval_scale;
        nnue_->policy_weight = policy_weight;
        nnue_->nnue_blend = nnue_blend;
        if (weights_path && weights_path[0] != '\0') {
            nnue_->load(weights_path);
        }

        num_threads_ = std::max(1, std::min(num_threads, 14));
        workers_.reserve(num_threads_);
        results_.resize(num_threads_);
        for (int i = 0; i < num_threads_; ++i) {
            WorkerRole role = ROLE_ANCHOR;
            if (num_threads_ >= 2 && i == num_threads_ - 1) role = ROLE_DFPN;
            else if (i == 0) role = ROLE_ANCHOR;
            else if (i == 1 || i == 3) role = ROLE_WIDE;
            else if (i == 2) role = ROLE_DEFENSIVE;
            else if (i == 4 || i == 5) role = ROLE_DEEP;
            else role = ROLE_DIVERSE;
            roles_.push_back(role);
            workers_.push_back(std::make_unique<NNUEWorker>(
                shared_.get(), nnue_.get(), &stop_flag_, &proven_mate_move_, &proven_mate_kind_, i, role
            ));
        }
        for (int t = 1; t < num_threads_; ++t) pool_.emplace_back([this, t]() { this->helper_loop(t); });
    }

    ~NNUEEngine() {
        { std::lock_guard<std::mutex> lk(pool_mtx_); shutdown_ = true; ++epoch_; }
        cv_start_.notify_all();
        for (auto& th : pool_) if (th.joinable()) th.join();
    }

    bool is_nnue_loaded() const { return nnue_ && nnue_->loaded; }
    void set_params(float eval_scale, float policy_weight, float nnue_blend) {
        nnue_->eval_scale = eval_scale;
        nnue_->policy_weight = policy_weight;
        nnue_->nnue_blend = nnue_blend;
        clear_tables();
    }
    void clear_tables() {
        shared_->clear();
        for (auto& w : workers_) w->clear_local();
    }

    float eval_board(const int8_t* board_225, int player, float* out_pol_225, float* out_inc_err) {
        int side = (player == 1) ? 0 : 1;
        workers_[0]->load_board(board_225);
        float v = workers_[0]->eval_nnue_raw(side, out_pol_225);
        if (out_inc_err) *out_inc_err = workers_[0]->verify_incremental_parity(board_225, side);
        return v;
    }

    int select_move(const int8_t* board_225, int player, int time_limit_ms,
                    int max_depth, int last_move, int* out_stats_8) {
        int side = (player == 1) ? 0 : 1;
        shared_->new_search();
        stop_flag_.store(false, std::memory_order_relaxed);
        proven_mate_move_.store(-1, std::memory_order_relaxed);
        proven_mate_kind_.store(0, std::memory_order_relaxed);

        workers_[0]->load_board(board_225);
        int quick_score = 0;
        int quick = workers_[0]->quick_root_check(side, quick_score);
        if (quick >= 0) {
            if (out_stats_8) {
                std::memset(out_stats_8, 0, 8 * sizeof(int));
                out_stats_8[1] = 1; out_stats_8[2] = quick_score;
            }
            return quick;
        }

        if (num_threads_ > 1) {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            std::memcpy(job_board_, board_225, CELLS);
            job_side_ = side; job_time_ms_ = time_limit_ms;
            job_max_depth_ = max_depth; job_last_move_ = last_move;
            active_helpers_ = num_threads_ - 1;
            ++epoch_;
        }
        if (num_threads_ > 1) cv_start_.notify_all();

        results_[0] = workers_[0]->run_pvs(side, time_limit_ms, max_depth, last_move);
        stop_flag_.store(true, std::memory_order_relaxed);

        if (num_threads_ > 1) {
            std::unique_lock<std::mutex> lk(pool_mtx_);
            cv_done_.wait(lk, [this]() { return active_helpers_ == 0; });
        }

        int total_nodes = 0, total_tt_fast = 0;
        for (int i = 0; i < num_threads_; ++i) {
            total_nodes += results_[i].nodes;
            total_tt_fast += results_[i].tt_fast_cutoffs;
        }

        int mate_mv = proven_mate_move_.load(std::memory_order_relaxed);
        int mate_kind = proven_mate_kind_.load(std::memory_order_relaxed);
        if (mate_mv >= 0) {
            if (out_stats_8) {
                out_stats_8[0] = total_nodes;
                out_stats_8[1] = (mate_kind == 1) ? 24 : 12;
                out_stats_8[2] = MATE_SCORE - 4;
                out_stats_8[3] = (mate_kind == 1) ? 1 : 0;
                out_stats_8[4] = (mate_kind == 2) ? 1 : 0;
                out_stats_8[5] = 0;
                out_stats_8[6] = num_threads_ - 1;
                out_stats_8[7] = total_tt_fast;
            }
            return mate_mv;
        }

        // Depth-Gated Pure-Strategy Portfolio Consensus (same proven Rev 3 rule!)
        int best_w = 0, mate_w = -1;
        for (int i = 0; i < num_threads_; ++i) {
            if (results_[i].best_move < 0 || results_[i].completed_depth == 0) continue;
            if (results_[i].best_score >= MATE_SCORE - 100) {
                if (mate_w < 0 || results_[i].best_score > results_[mate_w].best_score ||
                    (results_[i].best_score == results_[mate_w].best_score &&
                     roles_[mate_w] == ROLE_DEEP && roles_[i] != ROLE_DEEP)) {
                    mate_w = i;
                }
            }
        }

        if (mate_w >= 0) {
            best_w = mate_w;
        } else if (results_[0].used_cf) {
            best_w = 0;
        } else if (num_threads_ > 1) {
            int max_full_depth = 0;
            for (int i = 0; i < num_threads_; ++i) {
                if (roles_[i] == ROLE_DEEP) continue;
                if (results_[i].best_move < 0 || results_[i].completed_depth == 0) continue;
                if (results_[i].best_score > -MATE_SCORE + 1000 && results_[i].completed_depth > max_full_depth) {
                    max_full_depth = results_[i].completed_depth;
                }
            }
            if (max_full_depth == 0) max_full_depth = results_[0].completed_depth;

            auto role_weight = [](WorkerRole r) -> double {
                switch (r) {
                    case ROLE_ANCHOR: return 1.50;
                    case ROLE_WIDE: return 1.35;
                    case ROLE_DEFENSIVE: return 1.30;
                    case ROLE_DFPN: return 1.15;
                    case ROLE_DIVERSE: return 0.90;
                    case ROLE_DEEP: return 0.65;
                    default: return 0.50;
                }
            };

            double move_votes[CELLS]; std::memset(move_votes, 0, sizeof(move_votes));
            int move_rep_worker[CELLS]; for (int i = 0; i < CELLS; ++i) move_rep_worker[i] = -1;

            for (int i = 0; i < num_threads_; ++i) {
                int mv = results_[i].best_move, d = results_[i].completed_depth;
                if (mv < 0 || mv >= CELLS || d <= 0 || results_[i].best_score <= -MATE_SCORE + 1000) continue;
                if (roles_[i] == ROLE_DEEP) { if (d < max_full_depth + 1) continue; }
                else { if (d < max_full_depth) continue; }
                double w = role_weight(roles_[i]) * ((d > max_full_depth) ? 1.15 : 1.0);
                move_votes[mv] += w;
                int rep = move_rep_worker[mv];
                if (rep < 0 || (roles_[rep] == ROLE_DEEP && roles_[i] != ROLE_DEEP) || roles_[i] == ROLE_ANCHOR)
                    move_rep_worker[mv] = i;
            }
            if (results_[0].best_move >= 0 && results_[0].completed_depth >= max_full_depth &&
                results_[0].best_score > -MATE_SCORE + 1000) {
                move_votes[results_[0].best_move] += 0.25;
            }
            int chosen_mv = results_[0].best_move;
            double best_vote = -1.0;
            for (int i = 0; i < num_threads_; ++i) {
                int mv = results_[i].best_move;
                if (mv >= 0 && mv < CELLS && move_votes[mv] > best_vote) {
                    best_vote = move_votes[mv]; chosen_mv = mv;
                }
            }
            if (best_vote > 0.0 && chosen_mv >= 0 && move_rep_worker[chosen_mv] >= 0)
                best_w = move_rep_worker[chosen_mv];
        }

        if (out_stats_8) {
            out_stats_8[0] = total_nodes;
            out_stats_8[1] = results_[best_w].completed_depth;
            out_stats_8[2] = results_[best_w].best_score;
            out_stats_8[3] = 0; out_stats_8[4] = 0;
            out_stats_8[5] = results_[best_w].used_cf ? 1 : 0;
            out_stats_8[6] = best_w;
            out_stats_8[7] = total_tt_fast;
        }
        return results_[best_w].best_move;
    }

private:
    void helper_loop(int tid) {
        uint64_t seen_epoch = 0;
        while (true) {
            int8_t local_board[CELLS];
            int side, tms, maxd, lm;
            {
                std::unique_lock<std::mutex> lk(pool_mtx_);
                cv_start_.wait(lk, [this, seen_epoch]() { return shutdown_ || epoch_ != seen_epoch; });
                if (shutdown_) return;
                seen_epoch = epoch_;
                std::memcpy(local_board, job_board_, CELLS);
                side = job_side_; tms = job_time_ms_; maxd = job_max_depth_; lm = job_last_move_;
            }
            workers_[tid]->load_board(local_board);
            if (tid == num_threads_ - 1 && num_threads_ >= 2) {
                results_[tid] = WorkerResult{};
                auto t_start = std::chrono::steady_clock::now();
                workers_[tid]->run_dfpn_threat_solver(side, tms);
                if (!stop_flag_.load(std::memory_order_relaxed) &&
                    proven_mate_move_.load(std::memory_order_relaxed) < 0) {
                    int used_ms = static_cast<int>(
                        std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t_start
                        ).count()
                    );
                    int rem_ms = tms - used_ms;
                    if (rem_ms >= 5) {
                        // Reload cleanly so NNUE accumulators are 100% synced before fallback PVS!
                        workers_[tid]->load_board(local_board);
                        results_[tid] = workers_[tid]->run_pvs(side, rem_ms, maxd, lm);
                    }
                }
            } else {
                results_[tid] = workers_[tid]->run_pvs(side, tms, maxd, lm);
            }
            {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                if (--active_helpers_ == 0) cv_done_.notify_one();
            }
        }
    }

    int num_threads_;
    std::unique_ptr<SharedTables> shared_;
    std::unique_ptr<NNUEWeights> nnue_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<int> proven_mate_move_{-1};
    std::atomic<int> proven_mate_kind_{0};
    std::vector<WorkerRole> roles_;
    std::vector<std::unique_ptr<NNUEWorker>> workers_;
    std::vector<WorkerResult> results_;

    std::vector<std::thread> pool_;
    std::mutex pool_mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    int active_helpers_ = 0;
    bool shutdown_ = false;
    int8_t job_board_[CELLS];
    int job_side_ = 0, job_time_ms_ = 50, job_max_depth_ = 16, job_last_move_ = -1;
};

}  // namespace gemininnue

extern "C" {

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

API void* gnnue_create(int num_threads, const char* weights_path, float eval_scale, float policy_weight, float nnue_blend) {
    return new gemininnue::NNUEEngine(num_threads, weights_path, eval_scale, policy_weight, nnue_blend);
}
API void gnnue_destroy(void* ptr) { delete static_cast<gemininnue::NNUEEngine*>(ptr); }
API int gnnue_is_loaded(void* ptr) { return static_cast<gemininnue::NNUEEngine*>(ptr)->is_nnue_loaded() ? 1 : 0; }
API void gnnue_set_params(void* ptr, float eval_scale, float policy_weight, float nnue_blend) {
    static_cast<gemininnue::NNUEEngine*>(ptr)->set_params(eval_scale, policy_weight, nnue_blend);
}
API void gnnue_clear(void* ptr) { static_cast<gemininnue::NNUEEngine*>(ptr)->clear_tables(); }
API float gnnue_eval_board(void* ptr, const int8_t* board_225, int player, float* out_pol_225, float* out_inc_err) {
    return static_cast<gemininnue::NNUEEngine*>(ptr)->eval_board(board_225, player, out_pol_225, out_inc_err);
}
API int gnnue_select_move(void* ptr, const int8_t* board_225, int player, int time_limit_ms,
                          int max_depth, int last_move, int* out_stats_8) {
    return static_cast<gemininnue::NNUEEngine*>(ptr)->select_move(
        board_225, player, time_limit_ms, max_depth, last_move, out_stats_8
    );
}

}  // extern "C"
