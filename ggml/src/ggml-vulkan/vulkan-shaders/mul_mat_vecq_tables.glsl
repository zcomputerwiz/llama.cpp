// Tables and helpers that unpack the weights in mul_mat_vecq_row.comp and mul_mat_vecq_cols.comp.

#if defined(DATA_A_IQ1_S) || defined(DATA_A_IQ1_M)
void init_tables() {
    init_iq_shmem(gl_WorkGroupSize);
}
#elif defined(DATA_A_IQ4_XS) || defined(DATA_A_IQ4_NL) || defined(DATA_A_Q2_0)
shared uint bytes[256]; // the weights for the bits of one byte

void init_tables() {
#if defined(DATA_A_IQ4_XS) || defined(DATA_A_IQ4_NL)
    const uint values[4] = { 0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535 }; // kvalues_iq4nl
#endif
    [[unroll]] for (uint i0 = 0; i0 < 256; i0 += BLOCK_SIZE) {
        const uint i = i0 + gl_LocalInvocationIndex;
#if defined(DATA_A_IQ4_XS) || defined(DATA_A_IQ4_NL)
        bytes[i] = bits(values[i % 16 / 4], 8 * (i % 4), 8) | (bits(values[i / 64], 8 * (i / 16 % 4), 8) << 8);
#else
        const uvec4 x = (((uvec4(i, i >> 2, i >> 4, i >> 6) & 3) + 255) & 255) << uvec4(0, 8, 16, 24);
        bytes[i] = x.x | x.y | x.z | x.w;
#endif
    }
    barrier();
}
#elif defined(NEEDS_INIT_IQ_SHMEM)
#if defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_S)
#define NUM_SIGNS 256
#else
#define NUM_SIGNS 128
#endif

// To negate the bytes of a word: x ^ mask if all values are odd, else (x ^ mask) + ones.
#if defined(DATA_A_IQ3_S)
shared uvec2 sign_masks[NUM_SIGNS];
#else
shared uvec4 sign_masks[NUM_SIGNS];
#endif

// With 7 bits, the parity gives the last sign.
void init_tables() {
    init_iq_shmem(gl_WorkGroupSize);
    [[unroll]] for (uint i0 = 0; i0 < NUM_SIGNS; i0 += BLOCK_SIZE) {
        const uint i = i0 + gl_LocalInvocationIndex;
        if (NUM_SIGNS % BLOCK_SIZE == 0 || i < NUM_SIGNS) {
            const uint v = NUM_SIGNS == 128 ? i | ((bitCount(i) & 1) << 7) : i;
            const uvec2 b = (uvec2(v & 15, v >> 4) * 0x00204081u) & 0x01010101u;
#if defined(DATA_A_IQ3_S)
            sign_masks[i] = b * 0xfe;
#else
            sign_masks[i] = uvec4(b * 0xff, b);
#endif
        }
    }
    barrier();
}

uvec2 apply_signs(const uvec2 grid, const uint sign) {
#if defined(DATA_A_IQ3_S)
    return grid ^ sign_masks[sign];
#else
    const uvec4 m = sign_masks[sign];
    return (grid ^ m.xy) + m.zw;
#endif
}
#endif

// 2 * x + 1 for the low 4 bits of each byte
uint odd_bytes(const uint x) {
    return ((x & 0x0f0f0f0f) << 1) | 0x01010101;
}

// 16-bit indices from the bytes of l and h: 0 and 2, 1 and 3
uvec2 zip(const uint l, const uint h) {
    return uvec2((l & 0x00ff00ff) | ((h & 0x00ff00ff) << 8), ((l >> 8) & 0x00ff00ff) | (h & 0xff00ff00));
}
