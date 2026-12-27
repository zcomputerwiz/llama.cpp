// Weight blocks and activations of mul_mat_vecq_row.comp and mul_mat_vecq_cols.comp.

layout (binding = 0) readonly buffer A_WORDS {uint data_a_words[];};

#if defined(DATA_A_Q2_K)
#define BLOCK_BYTES 84
#elif defined(DATA_A_Q3_K) || defined(DATA_A_IQ3_S)
#define BLOCK_BYTES 110
#elif defined(DATA_A_Q4_K)
#define BLOCK_BYTES 144
#elif defined(DATA_A_Q5_K)
#define BLOCK_BYTES 176
#elif defined(DATA_A_Q6_K)
#define BLOCK_BYTES 210
#elif defined(DATA_A_IQ1_S)
#define BLOCK_BYTES 50
#elif defined(DATA_A_IQ1_M)
#define BLOCK_BYTES 56
#elif defined(DATA_A_IQ2_XXS)
#define BLOCK_BYTES 66
#elif defined(DATA_A_IQ2_XS)
#define BLOCK_BYTES 74
#elif defined(DATA_A_IQ2_S)
#define BLOCK_BYTES 82
#elif defined(DATA_A_IQ3_XXS)
#define BLOCK_BYTES 98
#elif defined(DATA_A_IQ4_XS)
#define BLOCK_BYTES 136
#elif defined(DATA_A_Q2_0)
#define BLOCK_BYTES 72 // 4 blocks of 64 weights
#elif defined(DATA_A_Q8_0)
#define BLOCK_BYTES 272 // 8 blocks of 32 weights
#elif defined(DATA_A_Q4_0) || defined(DATA_A_IQ4_NL)
#define BLOCK_BYTES 144 // 8 blocks of 32 weights
#else
#error unimplemented
#endif

#define NUM_WORDS ((BLOCK_BYTES + 3) / 4)
// Most IQ blocks start with 16 bits, then come 32-bit fields.
#if defined(NEEDS_INIT_IQ_SHMEM) && !defined(DATA_A_IQ1_M) && !defined(DATA_A_IQ4_XS)
#define FIELD_SHIFT 16
#else
#define FIELD_SHIFT 0
#endif

#define FOR(i, n) [[unroll]] for (uint i = 0; i < (n); ++i)
#define FOR_COLS FOR(c, NUM_COLS)

// The weights have the order that ggml_vk_reorder_weights makes: 4 words of each of 32 rows side by side, and each field starts a word.
layout (constant_id = 4) const bool REORDERED = false;

uint w[NUM_WORDS]; // the weight block
uint odd;          // 1 if the block starts in the middle of the first word
uint ib;           // the activation block

int32_t t[NUM_COLS]; // sums of products
int32_t m[NUM_COLS]; // sums of mins

void load_block(const uint row, const uint block, const uint num_blocks) {
    if (REORDERED) {
        const uint r = row % 32, base = (row / 32 * num_blocks + block) * (8 * BLOCK_BYTES), full = BLOCK_BYTES / 4;
        FOR(j, full) w[j] = data_a_words[base + (j / 4 < full / 4 ? j / 4 * 128 + r * 4 + j % 4 : j * 32 + r)];
        if (NUM_WORDS > full) w[NUM_WORDS - 1] = data_a_words[base + full * 32 + r / 2];
        odd = 0;
    } else {
        const uint ia = (row * num_blocks + block) * (BLOCK_BYTES / 2); // in 16-bit units
        odd = (block * (BLOCK_BYTES / 2)) % 2; // the number of blocks in a row is even
        FOR(j, NUM_WORDS) w[j] = data_a_words[ia / 2 + j];
    }
}

// the scale of a block with an odd number of 16-bit words
float half_word_scale() {
#if defined(DATA_A_Q3_K)
    const uint i = 27;
#else
    const uint i = REORDERED ? NUM_WORDS - 1 : 0;
#endif
    return unpackHalf2x16(w[i] >> (16 * (REORDERED ? gl_SubgroupInvocationID % 2 : odd))).x;
}

uint field(const uint i) {
    if (REORDERED) return w[i];
    return uint(((uint64_t(w[i + 1]) << 32) | w[i]) >> (FIELD_SHIFT + 16 * odd));
}

uint bits(const uint x, const uint o, const uint n) {
    return bitfieldExtract(x, int(o), int(n));
}

int32_t dot4(const uint q, const int32_t y, const int32_t sum) {
    return dotPacked4x8AccSatEXT(int32_t(q), y, sum);
}

// Loads that start after the first products of the previous step overlap the other products.
// The types with small tables have more subgroups in flight, for them this is slower.
#if defined(DATA_A_IQ1_S) || defined(DATA_A_IQ1_M) || defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_Q2_0)
const bool LOAD_AHEAD = false;
#else
const bool LOAD_AHEAD = true;
#endif

ivec4 y_next[NUM_COLS]; // 16 activations of each column

void load_y(const uint i) {
    FOR_COLS y_next[c] = data_b[ib].qs[i / 2][c][i % 2];
}
