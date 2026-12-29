// RMSNorm, one block per row, without a weight and scaled by one. The partial
// sums are in dynamic shared memory of one float a thread. Test fixture only.
// The tree reduction halves blockDim.x down to one, so the block must be a power of two: a
// block of any other size drops the partial sums of its last threads.
extern __shared__ float sums[];

__device__ float row_scale(const float* row, int width, float epsilon) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) sum += row[i] * row[i];
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) sums[threadIdx.x] += sums[threadIdx.x + half];
        __syncthreads();
    }
    return rsqrtf(sums[0] / width + epsilon);
}

extern "C" __global__ void rmsnorm_f32(const float* input, float* out, int width,
                                       float epsilon) {
    const float* row = input + (long)blockIdx.x * width;
    float scale = row_scale(row, width, epsilon);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        out[(long)blockIdx.x * width + i] = row[i] * scale;
    }
}

extern "C" __global__ void weighted_rmsnorm_f32(const float* input, const float* weight,
                                                float* out, int width, float epsilon) {
    const float* row = input + (long)blockIdx.x * width;
    float scale = row_scale(row, width, epsilon);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        out[(long)blockIdx.x * width + i] = row[i] * scale * weight[i];
    }
}
