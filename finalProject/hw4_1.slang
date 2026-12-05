static const float3 Gravity = float3(0, -9.8, 0);
static const float Floor = -0.97; 

[shader("compute")]
[numthreads(64, 1, 1)]
void compute_main(uint tid : SV_DispatchThreadID,
                  RWStructuredBuffer<float3> positions,
                  RWStructuredBuffer<float3> velocities,
                  uniform uint num_particles,
                  // time step size
                  uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.1. Your code below.
    velocities[tid] = velocities[tid] + Gravity * dt;
    positions[tid] = positions[tid] + velocities[tid] * dt;

    if (positions[tid].y <= Floor)
    {
        positions[tid].y = Floor;
        velocities[tid].y *= -1;
    }
}
