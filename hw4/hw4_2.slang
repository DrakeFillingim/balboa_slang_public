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
                         StructuredBuffer<float> rest_lengths,
                         uniform uint num_particles) {
    if (tid >= num_particles) {
        return;
    }

    // tid - 1 neighbor
    float3 correction = float3(0, 0, 0);
    int neighbors = 0;
    int j = tid - 1;
    if (j >= 0)
    {
        neighbors++;
        float3 xi = positions_in[tid];
        float3 xj = positions_in[j];
        float3 d = xj - xi;
        float l = rest_lengths[j]; // use point to left?

        float wi = inv_masses[tid];
        float wj = inv_masses[j];

        float3 xip = (wi / (wi + wj)) * (length(d) - l) * (d / length(d));

        correction += xip;
    }

    // tid + 1 neighbor
    j = tid + 1;
    if (j < num_particles)
    {
        neighbors++;
        float3 xi = positions_in[tid];
        float3 xj = positions_in[j];
        float3 d = xj - xi;
        float l = rest_lengths[tid]; // use point to left?

        float wi = inv_masses[tid];
        float wj = inv_masses[j];
 
        float3 xip = (wi / (wi + wj)) * (length(d) - l) * (d / length(d));

        correction += xip;
    }
    positions_out[tid] = positions_in[tid] + correction / neighbors;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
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
