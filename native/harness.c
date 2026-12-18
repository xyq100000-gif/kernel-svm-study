/* Host-only batch adapter for ctypes. Deploy parity.c and parity.h alone. */
#include "parity.h"

#ifdef _WIN32
#define TEST_API __declspec(dllexport)
#else
#define TEST_API
#endif

TEST_API size_t bench_view_size(void);
TEST_API size_t bench_work_size(void);
TEST_API int bench_load(par_model *out, const uint8_t *bytes, size_t n);
TEST_API int bench_validate(const par_model *model, size_t repetitions);
TEST_API int bench_run(const par_model *model, const uint8_t *rows, size_t n,
                       size_t width, double *scores, int reload);

size_t bench_view_size(void)
{
    return sizeof(par_model);
}

size_t bench_work_size(void)
{
    return sizeof(par_work);
}

int bench_load(par_model *out, const uint8_t *bytes, size_t n)
{
    return (int)par_load(out, bytes, n);
}

int bench_validate(const par_model *model, size_t repetitions)
{
    size_t i;
    par_model result;
    if (!model || !repetitions) {
        return PAR_ARGUMENT;
    }
    for (i = 0; i < repetitions; ++i) {
        par_status status = par_load(&result, model->bytes, model->length);
        if (status != PAR_OK) {
            return (int)status;
        }
    }
    return PAR_OK;
}

/* The caller owns n contiguous rows and n output slots. With reload enabled,
   repeat full model validation before each prediction on the same byte buffer. */
int bench_run(const par_model *model, const uint8_t *rows, size_t n,
              size_t width, double *scores, int reload)
{
    size_t i;
    par_work work;
    if (!model || !rows || !scores || !n || !width || n > SIZE_MAX / width) {
        return PAR_ARGUMENT;
    }
    for (i = 0; i < n; ++i) {
        par_model temporary;
        const par_model *current = model;
        par_status status;
        if (reload) {
            status = par_load(&temporary, model->bytes, model->length);
            if (status != PAR_OK) {
                return (int)status;
            }
            current = &temporary;
        }
        status = par_score(current, rows + i * width, width, &work, scores + i);
        if (status != PAR_OK) {
            return (int)status;
        }
    }
    return PAR_OK;
}
