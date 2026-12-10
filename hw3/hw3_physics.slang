import hw3_common;
/*

All rigidbodies need position (center of mass), velocity, rotation, angular velocity,
moment of inertia, inverse mass, and transforms LocalToWorld or WorldToLocal.

Split python and slang:

slang shaders: predict, project, update

*/

enum ColliderType
{
    Sphere,
    Box,
}

struct PrimitiveCollider
{
    ColliderType type;

    // local/relative to the rigidbody
    float3 position;
    float4 orientation;

    // for spheres: x is radius, yz are unused
    // for boxes: xyz is half extents
    float3 params;
}

struct Rigidbody
{
    float3 old_position;
    float3 position;
    float3 velocity;
    float4 old_orientation;
    float4 orientation;
    float3 angular_velocity;
    float inverse_mass;

    float3x3 inverse_moment_of_inertia;

    // collision, the colliders this body is made of
    uint collider_start;
    uint collider_end;

    // indices for the contact data
    uint contact_start;
    uint contact_end;
}

struct ContactData
{
    bool valid = false;

    int r1 = -1;
    int r2 = -1;

    float3 point = float3(0,0,0);
    float3 normal = float3(0,0,0);
    float depth = -1;

    float vn_prev;
}

static const float3 Gravity = float3(0, 0, 0);

// move objects according to their velocities
[shader("compute")]
[numthreads(64, 1, 1)]
void integrate(uint tid: SV_DispatchThreadID,
               uniform uint num_bodies,
               RWStructuredBuffer<Rigidbody> bodies,
               // time step size
               uniform float dt) {
    if (tid >= num_bodies) {
        return;
    }

    Rigidbody rb = bodies[tid];
    if (rb.inverse_mass == 0) return;

    // linear integration
    rb.old_position = rb.position;
    rb.velocity += Gravity * dt;
    rb.position += rb.velocity * dt;

    // angular integration
    rb.old_orientation = rb.orientation;
    // right now, assume there is no external torque
    float3 torque = float3(0, 0, 0);
    rb.angular_velocity += dt * mul(rb.inverse_moment_of_inertia, torque);

    rb.orientation += 0.5 * dt * multiply_quaternion(float4(rb.angular_velocity.xyz, 0), rb.orientation);
    rb.orientation = normalize(rb.orientation);

    bodies[tid] = rb;
}

// find collisions after we integrate
// some sort of acceleration structure would def help here
// how to give collision data to solve_constraints
// store only smallest distance?
// currently takes last one
[shader("compute")]
[numthreads(64, 1, 1)]
void detect_collision(uint tid: SV_DispatchThreadID,
                      uniform uint num_bodies,
                      uniform uint num_collisions,
                      StructuredBuffer<Rigidbody> bodies,
                      StructuredBuffer<PrimitiveCollider> colliders,
                      RWStructuredBuffer<ContactData> collisions) {
    if (tid >= num_bodies) {
        return;
    }
    collisions[tid].valid = false;

    Rigidbody rb1 = bodies[tid];

    for (int i = 0; i < num_bodies; i++)
    {
        if (i == tid) continue;

        Rigidbody rb2 = bodies[i];
        for (int j = rb1.collider_start; j < rb1.collider_end; j++)
        {
            PrimitiveCollider c1 = colliders[j];
            for (int k = rb2.collider_start; k < rb2.collider_end; k++)
            {
                PrimitiveCollider c2 = colliders[k];

                ContactData data = {};
                if (c1.type == ColliderType.Sphere && c2.type == ColliderType.Sphere)
                    if (CollideSphereSphere(rb1, rb2, tid, i, c1, c2, data))
                        collisions[tid] = data;
                if (c1.type == ColliderType.Sphere && c2.type == ColliderType.Box)
                    if (CollideSphereBox(rb1, rb2, tid, i, c1, c2, data))
                        collisions[tid] = data;
                if (c1.type == ColliderType.Box && c2.type == ColliderType.Sphere)
                    if (CollideSphereBox(rb2, rb1, i, tid, c2, c1, data))
                    {
                        // do some flipping because the solver makes some assumptions
                        data.normal *= -1;
                        data.r1 = tid;
                        data.r2 = i;
                        collisions[tid] = data;
                    }
                if (c1.type == ColliderType.Box && c2.type == ColliderType.Box) {}
                    // don't support box-box for time purposes.
            }
        }
    }
}

// not sure what to do here yet
// for each collision create constraint that forces the length to be 0?
// we have r1, r2, constraint direction is collision normal,
// constraint distance is penetration depth
[shader("compute")]
[numthreads(64, 1, 1)]
void solve_constraint(uint tid: SV_DispatchThreadID,
                      uniform uint num_bodies,
                      RWStructuredBuffer<Rigidbody> bodies,
                      StructuredBuffer<ContactData> collisions) {
    // runs per rigidbody again
    if (tid >= num_bodies) return;
    Rigidbody rb1 = bodies[tid];
    ContactData contact = collisions[tid];
    if (!contact.valid) return;

    Rigidbody rb2 = bodies[contact.r2];

    float3 r1 = contact.point - rb1.position;
    float3 rn1 = cross(r1, contact.normal);
    float w1 = rb1.inverse_mass + dot(rn1, mul(rb1.inverse_moment_of_inertia, rn1));
    float3 r2 = contact.point - rb2.position;
    float3 rn2 = cross(r2, contact.normal);
    float w2 = rb2.inverse_mass + dot(rn2, mul(rb2.inverse_moment_of_inertia, rn2));

    float lambda = contact.depth / (w1 + w2);
    float3 p = lambda * contact.normal;

    rb1.position += rb1.inverse_mass * p;
    rb1.orientation +=  0.5 * multiply_quaternion(float4(mul(rb1.inverse_moment_of_inertia, cross(r1, p)), 0), rb1.orientation);
    rb1.orientation = normalize(rb1.orientation);

    bodies[tid] = rb1;
}

// also updates things the renderer will pull from
[shader("compute")]
[numthreads(64, 1, 1)]
void update_velocity(uint tid: SV_DispatchThreadID,
                     uniform uint num_bodies,
                     uniform uint num_spheres,
                     RWStructuredBuffer<Rigidbody> bodies,
                     RWStructuredBuffer<Shape> shapes,
                     // time step size
                     uniform float dt) {
    if (tid >= num_bodies) {
        return;
    }

    Rigidbody rb = bodies[tid];

    // linear update
    rb.velocity = (rb.position - rb.old_position) / dt;

    // angular update
    float4 old_orientation = invert_quaternion(rb.old_orientation);
    float4 deltaq = multiply_quaternion(rb.orientation, old_orientation);
    rb.angular_velocity = 2 * float3(deltaq.x, deltaq.y, deltaq.z) / dt;    
    if (deltaq.w < 0.0) rb.angular_velocity *= -1;

    // set the matrices of shapes to rigidbody values so the renderer will see
    // the changes. transpose of rotation is inverse
    float3x3 rotation_matrix = matrix_from_quaternion(rb.orientation);
    float4x4 obj_to_world = float4x4(
        float4(rotation_matrix[0], rb.position.x),
        float4(rotation_matrix[1], rb.position.y),
        float4(rotation_matrix[2], rb.position.z),
        float4(0, 0, 0, 1)
    );
    float3x3 rotation_transpose = transpose(rotation_matrix);
    float3 rt = mul(rotation_transpose, -rb.position);
    float4x4 world_to_obj = float4x4(
        float4(rotation_transpose[0], rt.x),
        float4(rotation_transpose[1], rt.y),
        float4(rotation_transpose[2], rt.z),
        float4(0, 0, 0, 1)
    );

    shapes[tid].obj_to_world = obj_to_world;
    shapes[tid].world_to_obj = world_to_obj;
    bodies[tid] = rb;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void solve_velocity(uint tid: SV_DispatchThreadID,
                    uniform int num_bodies,
                    uniform float dt,
                    RWStructuredBuffer<Rigidbody> bodies,
                    StructuredBuffer<ContactData> collisions)
{
    if (tid >= num_bodies) return;

    float e = 0.8;
    ContactData c = collisions[tid];
    if (!c.valid) return;

    Rigidbody rb1 = bodies[tid];
    Rigidbody rb2 = bodies[c.r2];

    float3 r1 = c.point - rb1.position;
    float3 r2 = c.point - rb2.position;

    float3 v = (rb1.velocity + cross(rb1.angular_velocity, r1)) -
               (rb2.velocity + cross(rb2.angular_velocity, r2));
    float vn = dot(c.normal, v);

    float3 rn1 = cross(r1, c.normal);
    float3 rn2 = cross(r2, c.normal);
    float w1 = rb1.inverse_mass + dot(rn1, mul(rb1.inverse_moment_of_inertia, rn1));
    float w2 = rb2.inverse_mass + dot(rn2, mul(rb2.inverse_moment_of_inertia, rn2));
    if (w1 + w2 <= 0) return;

    // restitution
    float3 dv = c.normal * (-vn + max(-e * c.vn_prev, 0));
    float3 p = dv / (w1 + w2);
    rb1.velocity += rb1.inverse_mass * p;
    rb1.angular_velocity += mul(rb1.inverse_moment_of_inertia, cross(r1, p));
    bodies[tid] = rb1;
}

float4 multiply_quaternion(float4 q1, float4 q2)
{
    return float4(
        q1.x * q2.w + q1.w * q2.x + q1.y * q2.z - q1.z * q2.y,
        q1.y * q2.w + q1.w * q2.y + q1.z * q2.x - q1.x * q2.z,
        q1.z * q2.w + q1.w * q2.z + q1.x * q2.y - q1.y * q2.x,
        q1.w * q2.w - q1.x * q2.x - q1.y * q2.y - q1.z * q2.z
    );
}

float4 invert_quaternion(float4 q)
{
    return float4(q.x * -1, q.y * -1, q.z * -1, q.w);
}

float3 rotate_vector(float4 q, float3 v)
{
    float4 qv = float4(v.x, v.y, v.z, 0);
    return multiply_quaternion(q, multiply_quaternion(qv, invert_quaternion(q))).xyz;
}

float3x3 matrix_from_quaternion(float4 q)
{
    return float3x3(
        float3(1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y - q.w * q.z), 2 * (q.x * q.z + q.w * q.y)),
        float3(2 * (q.x * q.y + q.w * q.z), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z - q.w * q.x)),
        float3(2 * (q.x * q.z - q.w * q.y), 2 * (q.y * q.z + q.w * q.x), 1 - 2 *(q.x * q.x + q.y * q.y))
    );
}

bool CollideSphereSphere(Rigidbody r1, Rigidbody r2, uint r1ndx, uint r2ndx, PrimitiveCollider s1, 
                         PrimitiveCollider s2, out ContactData data)
{
    float3 p1 = r1.position + rotate_vector(r1.orientation, s1.position);
    float3 p2 = r2.position + rotate_vector(r2.orientation, s2.position);

    float3 mid = p1 - p2;
    float distance = length(mid);
    if (distance <= 0 || distance >= s1.params.x + s2.params.x) return false;

    float3 normal = mid / distance;
    data.valid = true;
    data.normal = normal;
    data.point = p1 + mid * 0.5;
    data.depth = s1.params.x + s2.params.x - distance;
    data.r1 = r1ndx;
    data.r2 = r2ndx;

    float3 v1 = r1.velocity + cross(r1.angular_velocity, data.point - r1.position);
    float3 v2 = r2.velocity + cross(r2.angular_velocity, data.point - r2.position);
    data.vn_prev = dot(data.normal, v1 - v2);

    return true;
}

bool CollideSphereBox(Rigidbody rs, Rigidbody rb, uint rsndx, uint rbndx, PrimitiveCollider s,
                      PrimitiveCollider b, out ContactData data)
{
    // all in world space
    float3 sphere_center = rs.position + rotate_vector(rs.orientation, s.position);
    float4 box_orientation = multiply_quaternion(rb.orientation, b.orientation);
    float3 box_center = rb.position + rotate_vector(rb.orientation, b.position);

    // bring sphere into box space
    float3 local_sphere = rotate_vector(invert_quaternion(box_orientation), sphere_center - box_center);

    if (any(abs(local_sphere) - float3(s.params.x, s.params.x, s.params.x) > b.params.xyz))
        return false;

    float3 closest_point = float3(0, 0, 0);
    float dist;

    for (int i = 0; i < 3; i++)
    {
        dist = local_sphere[i];
        if (dist > b.params[i]) dist = b.params[i];
        if (dist < -b.params[i]) dist = -b.params[i];
        closest_point[i] = dist;
    }

    dist = length(closest_point - local_sphere);
    if (dist > s.params.x) return false;

    float3 closest_point_world = box_center + rotate_vector(box_orientation, closest_point);
    data.valid = true;
    data.normal = normalize(sphere_center - closest_point_world);
    data.point = closest_point_world;
    data.depth = s.params.x - dist;
    data.r1 = rsndx;
    data.r2 = rbndx;
    float3 v1 = rs.velocity + cross(rs.angular_velocity, data.point - rs.position);
    float3 v2 = rb.velocity + cross(rb.angular_velocity, data.point - rb.position);
    data.vn_prev = dot(data.normal, v1 - v2);
    return true;
}