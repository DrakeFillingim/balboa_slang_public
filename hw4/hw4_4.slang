[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         // The CSR matrix data structure
                         StructuredBuffer<uint> row_ptr,
                         StructuredBuffer<uint> neighbors,
                         // Rest lengthes of the neighbor edges
                         StructuredBuffer<float> neighbor_rest,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }

    int start_row_ptr = row_ptr[tid];
    int end_row_ptr = row_ptr[tid + 1];

    // unclear how rest lengths are stored, tid or n, turns out to be i
    float3 correction = float3(0, 0, 0);
    float num_neighbors = 0;
    for (int i = start_row_ptr; i < end_row_ptr; i++)
    {
        int n = neighbors[i];
        correction += compute_correction(positions_in[tid], positions_in[n], neighbor_rest[i],
                                         inv_masses[tid], inv_masses[n]);
        num_neighbors++;
    }

    if (num_neighbors == 0) return;
    positions_out[tid] = positions_in[tid] + correction / num_neighbors;
}

float3 compute_correction(float3 xi, float3 xj, float l, float wi, float wj)
{
    float3 d = xj - xi;
    if (wi + wj == 0) return float3(0, 0, 0);
    return (wi / (wi + wj)) * (length(d) - l) * (d / length(d));
}