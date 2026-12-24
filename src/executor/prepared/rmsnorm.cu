// Scale-less RMSNorm, one block per row, its partial sums in dynamic shared
// memory of one float a thread. Test fixture only.
extern "C" __global__ void rmsnorm_f32(const float* input, float* out, int width,
                                       float epsilon) {
    extern __shared__ float sums[];
    const float* row = input + (long)blockIdx.x * width;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) sum += row[i] * row[i];
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) sums[threadIdx.x] += sums[threadIdx.x + half];
        __syncthreads();
    }
    float scale = rsqrtf(sums[0] / width + epsilon);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        out[(long)blockIdx.x * width + i] = row[i] * scale;
    }
}
