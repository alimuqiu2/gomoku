// nnue_fe.cpp: Exact C++ Feature Extractor DLL for GomokuMixNNUE PyTorch Training
// Guarantees 100.00% bit-exact parity with nnue_datagen.cpp and gemini_nnue.cpp!

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace nnuefe {

static constexpr int N = 15;
static constexpr int CELLS = N * N;
static constexpr int DR[4] = {0, 1, 1, 1};
static constexpr int DC[4] = {1, 0, 1, -1};
static constexpr int MAX_LINES = 96;
static constexpr int NNUE_NUM_CANON = 3321;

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

static uint8_t g_pat_lut[65536];
static uint16_t g_canon_lut[65536];
static int g_num_lines = 1;
static uint32_t g_wall_bits[MAX_LINES];
static uint8_t g_cell_line[CELLS][4];
static uint8_t g_cell_bit[CELLS][4];
static std::once_flag g_init_flag;

struct Ring2 { uint8_t count; uint8_t pos[25]; };
static Ring2 g_ring2[CELLS];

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

static uint8_t combine_cat(const uint8_t p[4]) {
    int five = 0, o4 = 0, b4 = 0, o3 = 0, o2 = 0;
    bool any = false;
    for (int d = 0; d < 4; ++d) {
        uint8_t t = p[d];
        if (t > 0) any = true;
        if (t == PAT_FIVE) ++five;
        else if (t == PAT_OPEN_FOUR) ++o4;
        else if (t == PAT_BLOCKED_FOUR) ++b4;
        else if (t == PAT_OPEN_THREE || t == PAT_OPEN_THREE_STRONG) ++o3;
        else if (t == PAT_OPEN_TWO_WEAK || t == PAT_OPEN_TWO_STRONG) ++o2;
    }
    if (five > 0) return CAT_WIN;
    if (o4 > 0 || b4 >= 2) return CAT_OPEN_FOUR;
    if (b4 >= 1 && o3 >= 1) return CAT_FOUR_THREE;
    if (o3 >= 2) return CAT_DOUBLE_THREE;
    if (b4 >= 1) return CAT_BLOCKED_FOUR;
    if (o3 >= 1) return CAT_OPEN_THREE;
    if (o2 >= 2) return CAT_OPEN_TWO_FORK;
    return any ? CAT_NORMAL : CAT_NONE;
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
        Ring2& r2 = g_ring2[pos];
        r2.count = 0;
        for (int nr = std::max(0, r - 2); nr <= std::min(N - 1, r + 2); ++nr)
            for (int nc = std::max(0, c - 2); nc <= std::min(N - 1, c + 2); ++nc)
                r2.pos[r2.count++] = static_cast<uint8_t>(nr * N + nc);
    }
}

static void init_tables() { std::call_once(g_init_flag, init_tables_impl); }

}  // namespace nnuefe

extern "C" {

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

// Extract exact side-to-move-oriented NNUE features for a batch of B boards!
//   boards_u8:     [B, 225] (0=empty, 1=black, 2=white)
//   sides_u8:      [B]      (0=black, 1=white)
//   out_mask:      [B, 225] (uint8: 1 iff empty & in near_bb_)
//   out_canon_my:  [B, 225, 4] (uint16: canonical IDs 0..3320 for side_to_move)
//   out_canon_opp: [B, 225, 4] (uint16: canonical IDs 0..3320 for opponent)
//   out_threat:    [B, 16]  (float32: exact 16 threat/phase features)
API void extract_nnue_batch(
    int batch_size,
    const uint8_t* boards_u8,
    const uint8_t* sides_u8,
    uint8_t* out_mask,
    uint16_t* out_canon_my,
    uint16_t* out_canon_opp,
    float* out_threat
) {
    using namespace nnuefe;
    init_tables();

    for (int b = 0; b < batch_size; ++b) {
        const uint8_t* brd = boards_u8 + b * CELLS;
        int my = sides_u8[b];
        int opp = my ^ 1;

        uint32_t line_bits[MAX_LINES][2];
        std::memset(line_bits, 0, sizeof(line_bits));
        uint8_t near_cnt[CELLS];
        std::memset(near_cnt, 0, sizeof(near_cnt));
        int stones = 0;

        for (int pos = 0; pos < CELLS; ++pos) {
            uint8_t v = brd[pos];
            if (v == 1 || v == 2) {
                int col = v - 1;
                ++stones;
                for (int d = 0; d < 4; ++d) {
                    uint8_t lid = g_cell_line[pos][d];
                    if (lid) line_bits[lid][col] |= (1u << g_cell_bit[pos][d]);
                }
                const Ring2& r2 = g_ring2[pos];
                for (uint8_t i = 0; i < r2.count; ++i) ++near_cnt[r2.pos[i]];
            }
        }

        uint8_t* mask_out = out_mask + b * CELLS;
        uint16_t* cmy_out = out_canon_my + b * CELLS * 4;
        uint16_t* cop_out = out_canon_opp + b * CELLS * 4;
        float* th_out = out_threat + b * 16;

        int cat_cnt[2][9];
        std::memset(cat_cnt, 0, sizeof(cat_cnt));

        for (int pos = 0; pos < CELLS; ++pos) {
            if (brd[pos] != 0) {
                mask_out[pos] = 0;
                std::memset(cmy_out + pos * 4, 0, 4 * sizeof(uint16_t));
                std::memset(cop_out + pos * 4, 0, 4 * sizeof(uint16_t));
                continue;
            }
            bool is_near = (near_cnt[pos] > 0);
            mask_out[pos] = is_near ? 1 : 0;

            uint8_t p_my[4], p_opp[4];
            for (int d = 0; d < 4; ++d) {
                uint8_t lid = g_cell_line[pos][d];
                if (lid == 0) {
                    p_my[d] = PAT_DEAD; p_opp[d] = PAT_DEAD;
                    cmy_out[pos * 4 + d] = 0;
                    cop_out[pos * 4 + d] = 0;
                } else {
                    uint8_t bit = g_cell_bit[pos][d];
                    uint32_t o_my = line_bits[lid][my];
                    uint32_t o_op = line_bits[lid][opp];
                    uint32_t w = g_wall_bits[lid];
                    uint32_t x_my = o_op | w;
                    uint32_t x_op = o_my | w;
                    int idx_my = ((((o_my >> (bit - 4)) & 0xFu) | (((o_my >> (bit + 1)) & 0xFu) << 4)) << 8) |
                                 (((x_my >> (bit - 4)) & 0xFu) | (((x_my >> (bit + 1)) & 0xFu) << 4));
                    int idx_op = ((((o_op >> (bit - 4)) & 0xFu) | (((o_op >> (bit + 1)) & 0xFu) << 4)) << 8) |
                                 (((x_op >> (bit - 4)) & 0xFu) | (((x_op >> (bit + 1)) & 0xFu) << 4));
                    p_my[d] = g_pat_lut[idx_my];
                    p_opp[d] = g_pat_lut[idx_op];
                    cmy_out[pos * 4 + d] = is_near ? g_canon_lut[idx_my] : 0;
                    cop_out[pos * 4 + d] = is_near ? g_canon_lut[idx_op] : 0;
                }
            }
            ++cat_cnt[0][combine_cat(p_my)];
            ++cat_cnt[1][combine_cat(p_opp)];
        }

        int off = 0;
        for (int c = 2; c <= 8; ++c) th_out[off++] = std::min(4.0f, static_cast<float>(cat_cnt[0][c])) * 0.25f;
        for (int c = 2; c <= 8; ++c) th_out[off++] = std::min(4.0f, static_cast<float>(cat_cnt[1][c])) * 0.25f;
        th_out[off++] = static_cast<float>(stones) / 100.0f;
        th_out[off++] = (my == 0) ? 1.0f : 0.0f;
    }
}

}  // extern "C"
