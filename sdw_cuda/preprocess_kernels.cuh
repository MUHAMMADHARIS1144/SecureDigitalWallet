/* =========================================================================
 * SecureDigitalWallet - CS426 Assignment 3
 * Device-only CUDA C kernels, split out so they can be compiled on their own.
 *
 * Kept free of host code and of <cuda_runtime.h> so that NVRTC can compile
 * this translation unit straight to PTX with no GPU and no nvcc present:
 *
 *     python scripts/verify_cuda_c.py
 *
 * preprocess_kernel.cu includes this header and adds the host self-test.
 * ========================================================================= */

#ifndef SDW_PREPROCESS_KERNELS_CUH
#define SDW_PREPROCESS_KERNELS_CUH

/* 16 x 16 = 256 threads per block: a multiple of the 32-thread warp, and
 * small enough that several blocks stay resident per SM.                   */
#ifndef BLOCK_X
#define BLOCK_X 16
#endif
#ifndef BLOCK_Y
#define BLOCK_Y 16
#endif

/* -------------------------------------------------------------------------
 * Kernel 1: bilinear resize + per-channel mean/std normalisation.
 *
 *   src : (src_h, src_w, 3) uint8, HWC, as decoded
 *   dst : (3, out_h, out_w) float, CHW, ready for the classifier
 *
 * One thread computes one output pixel and all three of its channels.
 * Half-pixel-centre alignment (align_corners=False):
 *     src_coord = (dst_coord + 0.5) * scale - 0.5
 * ------------------------------------------------------------------------- */
__global__ void resize_normalize_kernel(const unsigned char *__restrict__ src,
                                        float *__restrict__ dst,
                                        int src_h, int src_w,
                                        int out_h, int out_w,
                                        const float *__restrict__ mean,
                                        const float *__restrict__ stdv)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    /* Bounds guard: the last block row/column normally overhangs the output. */
    if (x >= out_w || y >= out_h) {
        return;
    }

    const float scale_y = (float)src_h / (float)out_h;
    const float scale_x = (float)src_w / (float)out_w;

    const float fy = ((float)y + 0.5f) * scale_y - 0.5f;
    const float fx = ((float)x + 0.5f) * scale_x - 0.5f;

    int y0 = (int)floorf(fy);
    int x0 = (int)floorf(fx);
    const float wy = fy - (float)y0;
    const float wx = fx - (float)x0;

    int y1 = y0 + 1;
    int x1 = x0 + 1;

    /* Replicate border. Clamp after computing the weights so interpolation
     * stays continuous at the image edge.                                  */
    y0 = min(max(y0, 0), src_h - 1);
    y1 = min(max(y1, 0), src_h - 1);
    x0 = min(max(x0, 0), src_w - 1);
    x1 = min(max(x1, 0), src_w - 1);

    const size_t plane = (size_t)out_h * (size_t)out_w;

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

/* -------------------------------------------------------------------------
 * Kernel 2: 3x3 Laplacian high-pass residual over a luminance plane.
 *
 *     [  0 -1  0 ]
 *     [ -1  4 -1 ]
 *     [  0 -1  0 ]
 *
 * Suppresses image content and leaves sensor noise plus edge energy. The
 * local energy of this residual is a standard image-forensics cue: a spliced
 * or retouched region carries a different noise floor from its host frame.
 * ------------------------------------------------------------------------- */
__global__ void highpass_residual_kernel(const float *__restrict__ gray,
                                         float *__restrict__ out,
                                         int h, int w)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= w || y >= h) {
        return;
    }

    const int ym = (y > 0) ? (y - 1) : 0;
    const int yp = (y < h - 1) ? (y + 1) : (h - 1);
    const int xm = (x > 0) ? (x - 1) : 0;
    const int xp = (x < w - 1) ? (x + 1) : (w - 1);

    const float centre = gray[(size_t)y * w + x];

    out[(size_t)y * w + x] = 4.0f * centre
                           - gray[(size_t)ym * w + x]
                           - gray[(size_t)yp * w + x]
                           - gray[(size_t)y * w + xm]
                           - gray[(size_t)y * w + xp];
}

#endif /* SDW_PREPROCESS_KERNELS_CUH */
