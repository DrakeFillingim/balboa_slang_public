float sphere(float3 p, float4 cr)
{
    return length(p - cr.xyz) - cr.w;
}

float plane(float3 p, float4 n)
{
    return dot(p, n.xyz) - n.w;
}

float3 compute_correction(float3 xi, float3 xj, float l, float wi, float wj)
{
    float3 d = xj - xi;
    if (wi + wj == 0) return float3(0, 0, 0);
    return (wi / (wi + wj)) * (length(d) - l) * (d / length(d));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void detect_collision(uint tid : SV_DispatchThreadID,
                      StructuredBuffer<float3> positions,
                      StructuredBuffer<float> inv_masses,
                      // Plane stores (a, b, c, d) where ax+by+cz=d
                      // a, b, c are normalized to a unit 3D vector
                      StructuredBuffer<float4> planes,
                      // Sphere stores center (xyz) + radius (w)
                      StructuredBuffer<float4> spheres,
                      // Contact plane: dot(n, x) = d, with unit normal n
                      // Set to (0, 0, 0, 0) if there is no contact
                      RWStructuredBuffer<float4> contact_planes,
                      uniform uint num_particles,
                      uniform uint num_planes,
                      uniform uint num_spheres,
                      // How much should we shift the generated 
                      // contact plane in the normal direction
                      // (similar to how we shifted the floor by 0.03
                      //  earlier)
                      uniform float collision_distance,
                      // When the signed distance function
                      // evaluates to a value below 
                      // contact_margin + collision_distance
                      // (even when it's positive), we count the
                      // particle to be inside the collider and
                      // a collision event has happened.
                      uniform float contact_margin) {
    if (tid >= num_particles) {
        return;
    }

    float min_contact = float.maxValue;
    float4 min_contact_plane = float4(0, 0, 0, 0);

    for (int i = 0; i < num_spheres; i++)
    {
        float d = sphere(positions[tid], spheres[i]);
        if (d < min_contact)
        {
            min_contact = d;
            float3 n = normalize(positions[tid] - spheres[i].xyz);
            min_contact_plane = float4(n, dot(n, spheres[i].xyz) + spheres[i].w);
        }
    }

    for (int i = 0; i < num_planes; i++)
    {
        float d = plane(positions[tid], planes[i]);
        if (d < min_contact)
        {
            min_contact = d;
            min_contact_plane = float4(planes[i]);
        }
    }

    if (min_contact < contact_margin + collision_distance)
    {
        min_contact_plane.w += collision_distance;
        contact_planes[tid] = min_contact_plane;
    }
    else contact_planes[tid] = float4(0, 0, 0, 0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void project_constraints(uint tid : SV_DispatchThreadID,
                         StructuredBuffer<float3> positions_in,
                         StructuredBuffer<float3> old_positions,
                         RWStructuredBuffer<float3> positions_out,
                         StructuredBuffer<float> inv_masses,
                         StructuredBuffer<uint> row_ptr,
                         StructuredBuffer<uint> neighbors,
                         StructuredBuffer<float> neighbor_rest,
                         // Contact plane: dot(n, x) = d, with unit normal n
                         StructuredBuffer<float4> contact_planes,
                         uniform uint num_particles,
                         uniform float static_friction,
                         uniform float kinetic_friction) {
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

    float3 x;
    if (num_neighbors == 0) x = positions_in[tid];
    else x = positions_in[tid] + correction / num_neighbors;

    if (all(contact_planes[tid] == float4(0, 0, 0, 0)))
    {
        positions_out[tid] = x;
        return;
    }

    float3 n = contact_planes[tid].xyz;
    float3 tangent = x - old_positions[tid] - dot(x - old_positions[tid], n) * n;
    float pen = plane(x, contact_planes[tid]);

    if (pen >= 0)
    {
        positions_out[tid] = x;
        return;
    }

    pen *= -1;
    // normal correction
    x += n * pen;

    // tangent correction
    if (length(tangent) <= static_friction * pen)
    {
        x -= tangent;
    }
    else
    {
        x -= normalize(tangent) * (kinetic_friction * pen);
    }

    positions_out[tid] = x;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid : SV_DispatchThreadID,
                     RWStructuredBuffer<float3> positions,
                     StructuredBuffer<float3> old_positions,
                     RWStructuredBuffer<float3> velocities,
                     StructuredBuffer<float> inv_masses,
                     uniform uint num_particles,
                     uniform float dt) {
    if (tid >= num_particles) {
        return;
    }
    // TODO: HW 4.5. Your code below.
    //if (inv_masses[tid] == 0) positions[tid] = old_positions[tid];
    velocities[tid] = (positions[tid] - old_positions[tid]) / dt;
}
