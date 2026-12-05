/*
 * smolbrain's native engine (chapter 14): the few loops NumPy can't do fast.
 *
 * Squeezed tables (chapters 9 and 12) are kept in 8 or 4 bits. NumPy can only
 * multiply float32 numbers, so it first unpacks the whole table: for a brain
 * writing one piece at a time, that's 95% of the time. These loops multiply
 * straight from the packed bytes, and unpack in one pass when unpacking is best.
 *
 * Tables are (rows, neurons), row after row. Every number in and out is float32.
 *
 * 8 bits: one int8 per number, times a scale per neuron.
 * 4 bits: two numbers per byte, the first one in the low half, each stored as
 *         1 to 15 for -7 to 7, with a scale for each group of 32 rows and neuron.
 *
 * Compiled on first use by smolbrain/backend/native.py, with the C compiler of
 * your machine. Plain C99, no library: nothing to install.
 */

#include <stdint.h>
#include <string.h>

#define GROUP 32

/* The number at place k of a 4-bit table: low half of byte k/2 if k is even. */
static float nibble(const uint8_t *codes, long k) {
    uint8_t byte = codes[k >> 1];
    return (float)((k & 1) ? (byte >> 4) : (byte & 15)) - 8.0f;
}

/* ------------------------------------------------------------ unpacking */

void unpack_8(const int8_t *codes, const float *scale, long rows, long neurons, float *out) {
    for (long i = 0; i < rows; i++) {
        const int8_t *row = codes + i * neurons;
        float *into = out + i * neurons;
        for (long j = 0; j < neurons; j++) {
            into[j] = (float)row[j] * scale[j];
        }
    }
}

void unpack_4(const uint8_t *codes, const float *scale, long rows, long neurons, float *out) {
    for (long i = 0; i < rows; i++) {
        const float *s = scale + (i / GROUP) * neurons;
        float *into = out + i * neurons;
        long k = i * neurons;
        for (long j = 0; j < neurons; j++) {
            into[j] = nibble(codes, k + j) * s[j];
        }
    }
}

/* ------------------------------------------------------------ x @ table */

/* y (examples, neurons) = x (examples, rows) @ table. */
void times_8(const float *x, long examples, const int8_t *codes, const float *scale, long rows,
             long neurons, float *y) {
    memset(y, 0, sizeof(float) * examples * neurons);
    for (long e = 0; e < examples; e++) {
        const float *xe = x + e * rows;
        float *ye = y + e * neurons;
        for (long i = 0; i < rows; i++) {
            float xi = xe[i];
            if (xi == 0.0f) continue;
            const int8_t *row = codes + i * neurons;
            for (long j = 0; j < neurons; j++) {
                ye[j] += xi * (float)row[j];
            }
        }
        for (long j = 0; j < neurons; j++) {
            ye[j] *= scale[j]; /* one scale per neuron: multiply once, at the end */
        }
    }
}

/* The same with 4 bits. Each group of 32 rows has its own scales: add up a group
 * in `sums`, then scale it into y. `sums` has room for `neurons` floats. */
void times_4(const float *x, long examples, const uint8_t *codes, const float *scale, long rows,
             long neurons, float *y, float *sums) {
    memset(y, 0, sizeof(float) * examples * neurons);
    for (long e = 0; e < examples; e++) {
        const float *xe = x + e * rows;
        float *ye = y + e * neurons;
        for (long start = 0; start < rows; start += GROUP) {
            long end = start + GROUP < rows ? start + GROUP : rows;
            memset(sums, 0, sizeof(float) * neurons);
            for (long i = start; i < end; i++) {
                float xi = xe[i];
                if (xi == 0.0f) continue;
                long k = i * neurons;
                if ((k & 1) == 0 && (neurons & 1) == 0) {
                    /* the row starts on a whole byte: two numbers per byte, in order */
                    const uint8_t *row = codes + (k >> 1);
                    for (long j = 0; j < neurons / 2; j++) {
                        uint8_t byte = row[j];
                        sums[2 * j] += xi * (float)((byte & 15) - 8);
                        sums[2 * j + 1] += xi * (float)((byte >> 4) - 8);
                    }
                } else {
                    for (long j = 0; j < neurons; j++) {
                        sums[j] += xi * nibble(codes, k + j);
                    }
                }
            }
            const float *s = scale + (start / GROUP) * neurons;
            for (long j = 0; j < neurons; j++) {
                ye[j] += sums[j] * s[j];
            }
        }
    }
}
