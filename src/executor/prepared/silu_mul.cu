// silu(gate) * up, element by element. Test fixture only.
extern "C" __global__ void silu_mul_f32(const float* gate, const float* up, float* out, int n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = gate[i];
        out[i] = x / (1.0f + __expf(-x)) * up[i];
    }
}
