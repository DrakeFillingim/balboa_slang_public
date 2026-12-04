struct BVHNode {
    float3 bbox_min;
    float3 bbox_max;

    // which BVH node we should skip
    // to if this node is totally not
    // intersecting the ray
    // if next_index < 0, then we don't
    // have the next node to skip to
    int next_index;

    uint triangle_begin;
    uint triangle_end;

    bool is_leaf;
};

float point_aabb_distance(float3 x, float3 bmin, float3 bmax) {
    return length(x - clamp(x, bmin, bmax));
}

struct ClosestPoint {
    float3 position;
    float3 bary;
};

// From https://iquilezles.org/articles/distfunctions/
ClosestPoint closest_point_triangle(
        float3 p, float3 a, float3 b, float3 c) {
    float3 ba = b - a, pa = p - a;
    float3 cb = c - b, pb = p - b;
    float3 ac = a - c, pc = p - c;
    float3 nor = cross(ba, ac);

    float t0 = clamp(dot(ba, pa) / dot(ba, ba), 0.0, 1.0);
    float t1 = clamp(dot(cb, pb) / dot(cb, cb), 0.0, 1.0);
    float t2 = clamp(dot(ac, pc) / dot(ac, ac), 0.0, 1.0);

    float3 q0 = a + ba * t0;
    float3 q1 = b + cb * t1;
    float3 q2 = c + ac * t2;

    if (sign(dot(cross(ba, nor), pa)) +
        sign(dot(cross(cb, nor), pb)) +
        sign(dot(cross(ac, nor), pc)) < 2.0) {

        float d0 = dot(p - q0, p - q0);
        float d1 = dot(p - q1, p - q1);
        float d2 = dot(p - q2, p - q2);

        if (d0 < d1 && d0 < d2)
            return {q0, float3(1.0 - t0, t0, 0.0)};
        if (d1 < d2)
            return {q1, float3(0.0, 1.0 - t1, t1)};
        return {q2, float3(t2, 0.0, 1.0 - t2)};
    }

    float inv_nor2 = 1.0 / dot(nor, nor);
    float3 q = p - nor * (dot(nor, pa) * inv_nor2);

    float wb = dot(cross(pa, ac), nor) * inv_nor2;
    float wc = dot(cross(pa, ba), nor) * inv_nor2;
    return {q, float3(1.0 - wb - wc, wb, wc)};
}

float sphere(float3 p, float4 cr)
{
    return length(p - cr.xyz) - cr.w;
}

float plane(float3 p, float4 n)
{
    return dot(p, n.xyz) - n.w;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void detect_collision(uint tid : SV_DispatchThreadID,
                      StructuredBuffer<float3> positions,
                      StructuredBuffer<float> inv_masses,
                      StructuredBuffer<float4> planes,
                      StructuredBuffer<float4> spheres,
                      StructuredBuffer<float3> mesh_vertices,
                      StructuredBuffer<float3> mesh_vertex_normals,
                      StructuredBuffer<uint3> mesh_triangles,
                      StructuredBuffer<BVHNode> bvh_nodes,
                      RWStructuredBuffer<float4> contact_planes,
                      uniform uint num_particles,
                      uniform uint num_planes,
                      uniform uint num_spheres,
                      uniform uint num_bvh_nodes,
                      uniform float collision_distance,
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

    float udist = contact_margin + collision_distance;
    float3 min_pos = float3(0, 0, 0);
    float3 min_ng = float3(0, 0, 0);
    bool found = false;
    int index = 0;
    while (index < num_bvh_nodes)
    {
        BVHNode cur = bvh_nodes[index];
        if (point_aabb_distance(positions[tid], cur.bbox_min, cur.bbox_max) < udist)
        {
            if (cur.is_leaf)
            {
                for (int i = cur.triangle_begin; i < cur.triangle_end; i++)
                {
                    uint3 tri = mesh_triangles[i];
                    float3 a = mesh_vertices[tri.x];
                    float3 b = mesh_vertices[tri.y];
                    float3 c = mesh_vertices[tri.z];
                    ClosestPoint p = closest_point_triangle(positions[tid], a, b, c);

                    float dist = length(p.position - positions[tid]);
                    if (dist < udist)
                    {
                        udist = dist;
                        float3 ng = normalize(cross(b - a, c - a));
                        float3 ns = normalize(p.bary.x * mesh_vertex_normals[tri.x] +
                                              p.bary.y * mesh_vertex_normals[tri.y] +
                                              p.bary.z * mesh_vertex_normals[tri.z]);
                        if (dot(ng, ns) < 0) ng = -ng;

                        // use ng as normal
                        min_pos = p.position;
                        min_ng = ng;
                        found = true;
                    }
                }
                
            }
            index++;
        }
        else index = cur.next_index;
        if (index < 0) break;
    }

    if (found)
    {
        float4 tri_plane = float4(min_ng, dot(min_ng, min_pos));
        float d = plane(positions[tid], tri_plane);
        if (d < min_contact)
        {
            min_contact = d;
            min_contact_plane = tri_plane;
        }
    }
    if (min_contact < contact_margin + collision_distance)
    {
        min_contact_plane.w += collision_distance;
        contact_planes[tid] = min_contact_plane;
    }
    else contact_planes[tid] = float4(0, 0, 0, 0);
}
