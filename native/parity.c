/* Read little-endian PAR3 bytes in place. No heap, packed structs or globals. */
#include "parity.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#if CHAR_BIT != 8 || FLT_RADIX != 2 || DBL_MANT_DIG < 53 || DBL_MAX_EXP < 1024
#error "PAR3 needs eight-bit bytes and at least binary64 double precision"
#endif

enum { LINEAR = 1, MLP = 2, RBF = 3, HEADER = 16 };
enum { WEIGHT, SCALE, CENTRE, GAMMA };

static uint32_t u16(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

static uint32_t u32(const uint8_t *p)
{
    return u16(p) | (u16(p + 2) << 16);
}

/* Non-finite words are rejected as integers before conversion at load time.
   memcpy works for unaligned files. The arithmetic fallback also supports
   platforms on which float and integer words have different byte orders. */
static double real32(const uint8_t *p)
{
    uint32_t bits = u32(p);
#if !defined(PAR_SOFT_FLOAT) && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 && FLT_MIN_EXP == -125
    if (sizeof(float) == sizeof(bits)) {
        const float marker = -13.25f;
        uint32_t check;
        memcpy(&check, &marker, sizeof(check));
        if (check == UINT32_C(0xc1540000)) {
            float result;
            memcpy(&result, &bits, sizeof(result));
            return (double)result;
        }
    }
#endif
    {
        int exponent = (int)((bits >> 23) & 255u);
        uint32_t mantissa = bits & UINT32_C(0x7fffff);
        double x;
        if (exponent != 0) {
            mantissa |= UINT32_C(0x800000);
        }
        x = ldexp((double)mantissa, exponent ? exponent - 150 : -149);
        return (bits >> 31) ? -x : x;
    }
}

static int valid_vector(const uint8_t *p, size_t count, int type)
{
    size_t i;
    for (i = 0; i < count; ++i, p += 4) {
        double value;
        if (((u32(p) >> 23) & 255u) == 255u) {
            return 0;
        }
        value = real32(p);
        if (fabs(value) > 1e6 || (type == SCALE && value <= 0.0)
            || (type == CENTRE && (value < 0.0 || value > 1.0))
            || (type == GAMMA && (value <= 0.0 || value > 10000.0))) {
            return 0;
        }
    }
    return 1;
}

static uint32_t layer_bytes(uint32_t in, uint32_t out, unsigned bits)
{
    return out * (bits == 8 ? in + 8u : 4u * in + 4u);
}

/* Check the complete length before forming any pointer into the payload.
   Even the biggest legal layer and the sum of both fit in uint32_t. */
static par_status layout(const uint8_t *p, size_t length)
{
    uint32_t d, h, o, need;
    unsigned kind, bits;
    if (length < HEADER) {
        return PAR_LENGTH;
    }
    if (memcmp(p, "PAR3", 4) != 0) {
        return PAR_FORMAT;
    }
    kind = p[4];
    bits = p[5];
    d = p[6];
    h = u16(p + 8);
    o = u16(p + 10);
    if (!((d == 64 && p[7] == 16) || (d == 16 && p[7] == 100))
        || (bits != 8 && bits != 32) || h > 4096) {
        return PAR_FORMAT;
    }
    switch (kind) {
    case LINEAR:
        if (h != 0 || o != 1 || bits != 32) {
            return PAR_FORMAT;
        }
        need = HEADER + layer_bytes(d, 1, bits);
        break;
    case MLP:
        if (!h || (o != 1 && o != 10)) {
            return PAR_FORMAT;
        }
        need = HEADER + layer_bytes(d, h, bits) + layer_bytes(h, o, bits);
        break;
    case RBF:
        if (!h || o != 1) {
            return PAR_FORMAT;
        }
        need = HEADER + h * (d * (bits / 8u) + 4u) + 4u;
        break;
    default:
        return PAR_FORMAT;
    }
    if (length != need) {
        return PAR_LENGTH;
    }
    if (kind == RBF) {
        if (!valid_vector(p + 12, 1, GAMMA)) {
            return PAR_PARAMETER;
        }
    } else if ((u32(p + 12) & UINT32_C(0x7fffffff)) != 0) {
        return PAR_PARAMETER;
    }
    return PAR_OK;
}

static int valid_dense(const uint8_t *p, size_t in, size_t out, unsigned bits)
{
    size_t n = in * out;
    if (bits == 32) {
        return valid_vector(p, n + out, WEIGHT);
    }
    return memchr(p, 128, n) == NULL && valid_vector(p + n, out, SCALE)
        && valid_vector(p + n + 4 * out, out, WEIGHT);
}

par_status par_load(par_model *out, const void *bytes, size_t length)
{
    const uint8_t *p = bytes;
    const uint8_t *payload;
    uint32_t d, h, o;
    unsigned bits;
    par_status status;
    if (!out) {
        return PAR_ARGUMENT;
    }
    out->bytes = NULL;
    out->length = 0;
    if (!p) {
        return PAR_ARGUMENT;
    }
    status = layout(p, length);
    if (status != PAR_OK) {
        return status;
    }
    bits = p[5];
    d = p[6];
    h = u16(p + 8);
    o = u16(p + 10);
    payload = p + HEADER;
    if (p[4] == RBF) {
        if ((bits == 32 && !valid_vector(payload, d * h, CENTRE))
            || !valid_vector(payload + d * h * (bits / 8u), h + 1, WEIGHT)) {
            return PAR_PARAMETER;
        }
    } else {
        if (!valid_dense(payload, d, h ? h : 1, bits)
            || (h && !valid_dense(payload + layer_bytes(d, h, bits), h, o, bits))) {
            return PAR_PARAMETER;
        }
    }
    out->bytes = p;
    out->length = length;
    return PAR_OK;
}

static double weight(const uint8_t *p, size_t i, unsigned bits)
{
    if (bits == 8) {
        int q = p[i];
        return (double)(q <= 127 ? q : q - 256);
    }
    return real32(p + 4 * i);
}

static double affine(double sum, const uint8_t *tail, size_t outputs, size_t i, unsigned bits)
{
    if (bits == 8) {
        sum *= real32(tail + 4 * i);
        tail += 4 * outputs;
    }
    return sum + real32(tail + 4 * i);
}

static double log_group(const double *v, size_t parity)
{
    size_t i;
    double maximum = v[parity];
    double total = 0.0;
    for (i = parity + 2; i < 10; i += 2) {
        if (v[i] > maximum) {
            maximum = v[i];
        }
    }
    for (i = parity; i < 10; i += 2) {
        total += exp(v[i] - maximum);
    }
    return maximum + log(total);
}

static double dense_score(const uint8_t *p, const uint8_t *row, double *z)
{
    const uint8_t *layer = p + HEADER;
    size_t d = p[6], hidden = u16(p + 8), outputs = u16(p + 10);
    size_t n = hidden ? hidden : 1;
    unsigned bits = p[5], width = bits / 8u;
    const uint8_t *tail = layer + n * d * width;
    const uint8_t *next = tail + n * (bits == 8 ? 8u : 4u);
    size_t i, j;
    for (j = 0; j < outputs; ++j) {
        z[j] = 0.0;
    }
    for (i = 0; i < n; ++i) {
        double a = 0.0;
        for (j = 0; j < d; ++j) {
            a += ((double)row[j] / p[7]) * weight(layer, i * d + j, bits);
        }
        a = affine(a, tail, n, i, bits);
        if (!hidden) {
            return a;
        }
        /* Each ReLU value is consumed immediately. No hidden vector. */
        if (a > 0.0) {
            for (j = 0; j < outputs; ++j) {
                z[j] += a * weight(next, j * n + i, bits);
            }
        }
    }
    tail = next + n * outputs * width;
    for (j = 0; j < outputs; ++j) {
        z[j] = affine(z[j], tail, outputs, j, bits);
    }
    return outputs == 1 ? z[0] : log_group(z, 1) - log_group(z, 0);
}

static double rbf_score(const uint8_t *p, const uint8_t *row)
{
    const uint8_t *centres = p + HEADER;
    size_t d = p[6], h = u16(p + 8);
    unsigned bits = p[5];
    const uint8_t *coef = centres + d * h * (bits / 8u);
    double gamma = real32(p + 12);
    double sum = 0.0;
    size_t i, j;
    for (i = 0; i < h; ++i) {
        double norm = 0.0;
        for (j = 0; j < d; ++j) {
            size_t k = i * d + j;
            double centre = bits == 8 ? centres[k] / 255.0 : real32(centres + 4 * k);
            double delta = (double)row[j] / p[7] - centre;
            norm += delta * delta;
        }
        sum += real32(coef + 4 * i) * exp(-gamma * norm);
    }
    return sum + real32(coef + 4 * h);
}

par_status par_score(const par_model *model, const uint8_t *row, size_t width,
                     par_work *work, double *score)
{
    const uint8_t *p;
    par_status status;
    double value;
    size_t i;
    if (!model || !model->bytes || !row || !work || !score) {
        return PAR_ARGUMENT;
    }
    p = model->bytes;
    status = layout(p, model->length);
    if (status != PAR_OK) {
        return status;
    }
    if (width != p[6]) {
        return PAR_INPUT;
    }
    for (i = 0; i < width; ++i) {
        if (row[i] > p[7]) {
            return PAR_INPUT;
        }
    }
    value = p[4] == RBF ? rbf_score(p, row) : dense_score(p, row, work->logits);
    if (!isfinite(value)) {
        return PAR_RESULT;
    }
    *score = value;
    return PAR_OK;
}
