static const float3 Gravity = float3(0, -9.8, 0);
static const float Floor = -0.97;

[shader("compute")]
[numthreads(64, 1, 1)]
void predict(uint tid : SV_DispatchThreadID,
             // Updated position
             RWStructuredBuffer<float3> positions,
             // Store the position before update
             RWStructuredBuffer<float3> old_positions,
             RWStructuredBuffer<float3> velocities,
             StructuredBuffer<float> inv_masses,
             uniform uint num_particles,
             // time step size
             uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.2. Your code below.
    velocities[tid] += Gravity * dt;
    old_positions[tid] = positions[tid];
    if (inv_masses[tid] != 0) positions[tid] = old_positions[tid] + velocities[tid] * dt;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         uniform int2 grid_size,
                         uniform float2 spacing) {
    if (tid >= grid_size.x * grid_size.y) {
        return;
    }
    // TODO: HW 4.3. Your code below.

    float3 correction = float3(0, 0, 0);
    int neighbors = 0;

    int col = tid % grid_size.x;
    int row = tid / grid_size.x;

    // structure
    for (int x = -1; x <= 1; x += 2)
    {
        if (col + x < 0 || col + x >= grid_size.x) continue;
        float rest_length = spacing.x;
        correction += compute_correction(positions_in[tid], positions_in[tid + x],
                                         rest_length, inv_masses[tid], inv_masses[tid + x]);
        neighbors++;
    }
    for (int y = -1; y <= 1; y += 2)
    {
        int pos = tid + grid_size.x * y;
        if (row + y < 0 || row + y >= grid_size.y) continue;
        correction += compute_correction(positions_in[tid], positions_in[pos],
                                         spacing.y, inv_masses[tid], inv_masses[pos]);
        neighbors++;
    }

    // shearing
    for (int x = -1; x <= 1; x += 2)
    {
        if (col + x < 0 || col + x >= grid_size.x) continue;
        for (int y = -1; y <= 1; y += 2)
        {
            if (row + y < 0 || row + y >= grid_size.y) continue;
            int pos = tid + x + grid_size.x * (y);
            float rest_length = length(spacing);
            correction += compute_correction(positions_in[tid], positions_in[pos],
                                             length(spacing), inv_masses[tid], 
                                             inv_masses[pos]);
            neighbors++;
        }
    }

    // bending
    for (int x = -2; x <= 2; x += 4)
    {
        if (col + x < 0 || col + x >= grid_size.x) continue;
        float rest_length = 2 * spacing.x;
        correction += compute_correction(positions_in[tid], positions_in[tid + x],
                                         rest_length, inv_masses[tid], inv_masses[tid + x]);
        neighbors++;
    }
    for (int y = -2; y <= 2; y += 4)
    {
        int pos = tid + grid_size.x * y;
        if (row + y < 0 || row + y >= grid_size.y) continue;
        correction += compute_correction(positions_in[tid], positions_in[pos],
                                         2 * spacing.y, inv_masses[tid], inv_masses[pos]);
        neighbors++;
    }

    if (neighbors == 0) return;
    positions_out[tid] = positions_in[tid] + correction / neighbors;
}

float3 compute_correction(float3 xi, float3 xj, float l, float wi, float wj)
{
    float3 d = xj - xi;
    if (wi + wj == 0) return float3(0, 0, 0);
    return (wi / (wi + wj)) * (length(d) - l) * (d / length(d));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid: SV_DispatchThreadID,
                     RWStructuredBuffer<float3> positions,
                     StructuredBuffer<float3> old_positions,
                     RWStructuredBuffer<float3> velocities,
                     StructuredBuffer<float> inv_masses,
                     uniform uint num_particles,
                     // time step size
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.2. Your code below.
    if (positions[tid].y <= Floor)
    {
        positions[tid].y = Floor;
    }
    velocities[tid] = (positions[tid] - old_positions[tid]) / dt;
}
