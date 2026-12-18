#ifndef PARITY_H
#define PARITY_H

#include <stddef.h>
#include <stdint.h>

/* Borrowed bytes. Load once, keep the entire buffer alive and immutable.
   The model can be shared. Each concurrent prediction needs its own work. */
typedef struct {
    const uint8_t *bytes;
    size_t length;
} par_model;

typedef struct {
    double logits[10];
} par_work;

typedef enum {
    PAR_OK = 0,
    PAR_ARGUMENT,
    PAR_FORMAT,
    PAR_LENGTH,
    PAR_PARAMETER,
    PAR_INPUT,
    PAR_RESULT
} par_status;

/* On failure, a supplied output view is reset to empty. */
par_status par_load(par_model *out, const void *bytes, size_t length);

/* The raw row contains exactly width byte-valued features, without a label.
   A strictly positive score denotes odd. On failure *score stays unchanged.
   Input buffers, work and output must be distinct. */
par_status par_score(const par_model *model, const uint8_t *row, size_t width,
                     par_work *work, double *score);

#endif
