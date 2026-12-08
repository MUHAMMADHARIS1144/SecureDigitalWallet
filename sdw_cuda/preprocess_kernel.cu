/* =========================================================================
 * SecureDigitalWallet - CS426 Assignment 3
 * CUDA C reference implementation of the preprocessing kernels.
 *
 * The application runs these kernels through numba.cuda (see preprocess.py),
 * which compiles the identical arithmetic to PTX via NVVM. This file is the
 * hand-written CUDA C equivalent, provided because the assignment asks for
 * CUDA C/C++ *or* Numba CUDA and because it makes the launch configuration,
 * the explicit cudaMemcpy transfers and the synchronisation points concrete.
 *
 * Build and run the self-test (requires nvcc + an NVIDIA GPU):
 *     make -C sdw_cuda test
 * or:
 *     nvcc -O3 -arch=sm_60 -o sdw_cuda/build/preprocess_test \
 *          sdw_cuda/preprocess_kernel.cu && ./sdw_cuda/build/preprocess_test
 *
 * The self-test compares each GPU kernel against a sequential CPU
 * implementation of the same formula and prints the maximum absolute
 * difference, which must be <= 1e-5.
 * ========================================================================= */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _err = (call);                                            \
        if (_err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s at %s:%d -> %s\n",            \
                         cudaGetErrorName(_err), __FILE__, __LINE__,          \
                         cudaGetErrorString(_err));                           \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

/* The two __global__ kernels live in a device-only header so that NVRTC
 * can compile them without nvcc. See scripts/verify_cuda_c.py.          */
#include "preprocess_kernels.cuh"

/* =========================================================================
 * Host-side self-test
 * ========================================================================= */

static void resize_normalize_cpu(const unsigned char *src, float *dst,
                                 int src_h, int src_w, int out_h, int out_w,
                                 const float *mean, const float *stdv)
{
    const float scale_y = (float)src_h / (float)out_h;
    const float scale_x = (float)src_w / (float)out_w;
    const size_t plane = (size_t)out_h * (size_t)out_w;

    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            const float fy = ((float)y + 0.5f) * scale_y - 0.5f;
            const float fx = ((float)x + 0.5f) * scale_x - 0.5f;
            int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
            const float wy = fy - (float)y0, wx = fx - (float)x0;
            int y1 = y0 + 1, x1 = x0 + 1;
            y0 = y0 < 0 ? 0 : (y0 > src_h - 1 ? src_h - 1 : y0);
            y1 = y1 < 0 ? 0 : (y1 > src_h - 1 ? src_h - 1 : y1);
            x0 = x0 < 0 ? 0 : (x0 > src_w - 1 ? src_w - 1 : x0);
            x1 = x1 < 0 ? 0 : (x1 > src_w - 1 ? src_w - 1 : x1);
            for (int c = 0; c < 3; ++c) {
                const float v00 = (float)src[((size_t)y0 * src_w + x0) * 3 + c];
                const float v01 = (float)src[((size_t)y0 * src_w + x1) * 3 + c];
                const float v10 = (float)src[((size_t)y1 * src_w + x0) * 3 + c];
                const float v11 = (float)src[((size_t)y1 * src_w + x1) * 3 + c];
                const float top = v00 + (v01 - v00) * wx;
                const float bot = v10 + (v11 - v10) * wx;
                const float value = top + (bot - top) * wy;
                dst[(size_t)c * plane + (size_t)y * out_w + x] =
                    (value / 255.0f - mean[c]) / stdv[c];
            }
        }
    }
}

static void highpass_residual_cpu(const float *gray, float *out, int h, int w)
{
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int ym = (y > 0) ? (y - 1) : 0;
            const int yp = (y < h - 1) ? (y + 1) : (h - 1);
            const int xm = (x > 0) ? (x - 1) : 0;
            const int xp = (x < w - 1) ? (x + 1) : (w - 1);
            out[(size_t)y * w + x] = 4.0f * gray[(size_t)y * w + x]
                                   - gray[(size_t)ym * w + x]
                                   - gray[(size_t)yp * w + x]
                                   - gray[(size_t)y * w + xm]
                                   - gray[(size_t)y * w + xp];
        }
    }
}

static double max_abs_diff(const float *a, const float *b, size_t n)
{
    double worst = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > worst) {
            worst = d;
        }
    }
    return worst;
}

int main(void)
{
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::fprintf(stderr, "No CUDA device found.\n");
        return EXIT_FAILURE;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU device evidence\n");
    std::printf("  name                 : %s\n", prop.name);
    std::printf("  compute capability   : %d.%d\n", prop.major, prop.minor);
    std::printf("  multiprocessors      : %d\n", prop.multiProcessorCount);
    std::printf("  warp size            : %d\n", prop.warpSize);
    std::printf("  max threads / block  : %d\n", prop.maxThreadsPerBlock);
    std::printf("  global memory        : %.1f MiB\n\n",
                (double)prop.totalGlobalMem / 1048576.0);

    const int src_h = 384, src_w = 512;
    const int out_h = 128, out_w = 128;
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stdv[3] = {0.229f, 0.224f, 0.225f};

    const size_t src_n = (size_t)src_h * src_w * 3;
    const size_t dst_n = (size_t)3 * out_h * out_w;
    const size_t gray_n = (size_t)src_h * src_w;

    unsigned char *h_src = (unsigned char *)std::malloc(src_n);
    float *h_dst = (float *)std::malloc(dst_n * sizeof(float));
    float *h_ref = (float *)std::malloc(dst_n * sizeof(float));
    float *h_gray = (float *)std::malloc(gray_n * sizeof(float));
    float *h_res = (float *)std::malloc(gray_n * sizeof(float));
    float *h_res_ref = (float *)std::malloc(gray_n * sizeof(float));
    if (!h_src || !h_dst || !h_ref || !h_gray || !h_res || !h_res_ref) {
        std::fprintf(stderr, "host allocation failed\n");
        return EXIT_FAILURE;
    }

    std::srand(20260426u);
    for (size_t i = 0; i < src_n; ++i) {
        h_src[i] = (unsigned char)(std::rand() & 0xFF);
    }
    for (size_t i = 0; i < gray_n; ++i) {
        h_gray[i] = (float)(std::rand() % 256);
    }

    /* ---- device allocations ------------------------------------------- */
    unsigned char *d_src = nullptr;
    float *d_dst = nullptr, *d_mean = nullptr, *d_std = nullptr;
    float *d_gray = nullptr, *d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, src_n));
    CUDA_CHECK(cudaMalloc(&d_dst, dst_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mean, 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_std, 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gray, gray_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_res, gray_n * sizeof(float)));

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    float ms_h2d = 0.0f, ms_k1 = 0.0f, ms_k2 = 0.0f, ms_d2h = 0.0f;

    /* ---- host -> device ----------------------------------------------- */
    CUDA_CHECK(cudaEventRecord(ev_start));
    CUDA_CHECK(cudaMemcpy(d_src, h_src, src_n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mean, mean, 3 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_std, stdv, 3 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gray, h_gray, gray_n * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms_h2d, ev_start, ev_stop));

    /* ---- kernel 1 ----------------------------------------------------- */
    const dim3 block(BLOCK_X, BLOCK_Y);
    const dim3 grid1((out_w + BLOCK_X - 1) / BLOCK_X,
                     (out_h + BLOCK_Y - 1) / BLOCK_Y);
    std::printf("kernel 1 launch: grid(%u,%u) block(%u,%u) = %u threads\n",
                grid1.x, grid1.y, block.x, block.y,
                grid1.x * grid1.y * block.x * block.y);

    CUDA_CHECK(cudaEventRecord(ev_start));
    resize_normalize_kernel<<<grid1, block>>>(d_src, d_dst, src_h, src_w,
                                              out_h, out_w, d_mean, d_std);
    CUDA_CHECK(cudaEventRecord(ev_stop));
    /* Launches are asynchronous. Synchronise before reading any timing. */
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&ms_k1, ev_start, ev_stop));

    /* ---- kernel 2 ----------------------------------------------------- */
    const dim3 grid2((src_w + BLOCK_X - 1) / BLOCK_X,
                     (src_h + BLOCK_Y - 1) / BLOCK_Y);
    std::printf("kernel 2 launch: grid(%u,%u) block(%u,%u) = %u threads\n\n",
                grid2.x, grid2.y, block.x, block.y,
                grid2.x * grid2.y * block.x * block.y);

    CUDA_CHECK(cudaEventRecord(ev_start));
    highpass_residual_kernel<<<grid2, block>>>(d_gray, d_res, src_h, src_w);
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&ms_k2, ev_start, ev_stop));

    /* ---- device -> host ----------------------------------------------- */
    CUDA_CHECK(cudaEventRecord(ev_start));
    CUDA_CHECK(cudaMemcpy(h_dst, d_dst, dst_n * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_res, d_res, gray_n * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms_d2h, ev_start, ev_stop));

    /* ---- CPU reference ------------------------------------------------ */
    resize_normalize_cpu(h_src, h_ref, src_h, src_w, out_h, out_w, mean, stdv);
    highpass_residual_cpu(h_gray, h_res_ref, src_h, src_w);

    const double d1 = max_abs_diff(h_dst, h_ref, dst_n);
    const double d2 = max_abs_diff(h_res, h_res_ref, gray_n);

    std::printf("timing (cudaEvent)\n");
    std::printf("  host -> device : %8.4f ms\n", ms_h2d);
    std::printf("  kernel 1       : %8.4f ms\n", ms_k1);
    std::printf("  kernel 2       : %8.4f ms\n", ms_k2);
    std::printf("  device -> host : %8.4f ms\n\n", ms_d2h);

    std::printf("correctness vs sequential CPU reference\n");
    std::printf("  kernel 1 max|gpu-cpu| : %.3e  %s\n", d1,
                (d1 <= 1e-5) ? "PASS" : "FAIL");
    std::printf("  kernel 2 max|gpu-cpu| : %.3e  %s\n", d2,
                (d2 <= 1e-5) ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_mean));
    CUDA_CHECK(cudaFree(d_std));
    CUDA_CHECK(cudaFree(d_gray));
    CUDA_CHECK(cudaFree(d_res));
    std::free(h_src); std::free(h_dst); std::free(h_ref);
    std::free(h_gray); std::free(h_res); std::free(h_res_ref);

    const bool ok = (d1 <= 1e-5) && (d2 <= 1e-5);
    std::printf("\n%s\n", ok ? "ALL CHECKS PASSED" : "CHECKS FAILED");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
