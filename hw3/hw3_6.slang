import hw3_common;


[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid: SV_DispatchThreadID,
                  uniform float3 background,
                  uniform Camera camera,
                  StructuredBuffer<Shape> shapes,
                  uniform int num_shapes,
                  StructuredBuffer<Sphere> spheres,
                  StructuredBuffer<TriangleMesh> meshes,
                  StructuredBuffer<float3> vertices,
                  StructuredBuffer<float3> vertex_normals,
                  StructuredBuffer<uint3> triangles,
                  StructuredBuffer<BVHNode> bvh_nodes,
                  StructuredBuffer<PointLight> lights,
                  uniform int num_lights,
                  uniform int max_depth,
                  RWTexture2D<float4> image, RWStructuredBuffer<PixelInfo> pixels,
                  RWStructuredBuffer<ShapeColors> shape_colors) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }
    image[tid] = float4(background, 1);
    if (tid.x % 4 != 0 || tid.y % 4 != 0) {
        return;
    }
    image[tid] = float4(background, 1);
    uint2 screenTid = tid;
    uint pixelIdx = tid.y * width + tid.x;
    uint pixelIdxMax = width * height - 1;
    //PIXELIZE
    tid /= 4;
    tid *= 4;
    uint2 tid_center = tid + uint2(2, 2); //center of pixel square
    float aspect = float(width) / height;
    
    
    pixels[pixelIdx].color = float4(background, 1);
    
    
    // transform from screen to projected camera space

    float new_width = tan(radians(camera.fov_x) / 2);
    float new_height = new_width / aspect;
    
    float2 pixel_center = 2.0 * (float2(tid_center) / float2(width, height) - float2(0.5, 0.5));
    pixel_center.y *= -new_height;
    pixel_center.x *= new_width;


    float3 camera_position = xform_pt(camera.cam_to_world, float3(0, 0, 0)); // new camera position in world

    float3 dir = float3(pixel_center, -1);                  // direction of pixel ray // NOTE: not normalized
    float3 world_dir = xform_vec(camera.cam_to_world, dir); // pixel ray in world space

    Intersection intsec = compute_ray_intersection(camera_position, world_dir, num_shapes,
                                                   shapes, spheres, meshes, vertices, triangles, bvh_nodes);

    if (!intsec.found) {
        pixels[pixelIdx].shape_id = -1;
        pixels[pixelIdx].z = float.maxValue; //I think z is meant to be negative.. lets hope..
        return;
    }
    
    // found an intersection
    Shape cur_shape = intsec.shape;
    float3 cur_hit = camera_position + intsec.root * world_dir;
    float3 cur_normal = compute_normal(intsec, cur_hit, vertex_normals);
    float3 cur_ray = world_dir;
    pixels[pixelIdx].shape_id = intsec.shape_id;
    pixels[pixelIdx].z = intsec.root;
    float3 c = float3(0);
    float3 throughput = float3(1, 1, 1);
    int reflect_num = 0; //track number of times a light been reflected
    int reflectShapeId = -1;
    for (int i = 0; i < max_depth; i++) // for each bounce (if applicable)
    {
        float3 kr = cur_shape.Kr;
        if (kr.x > 0 || kr.y > 0 || kr.z > 0) // is the surface reflective
        {
            c += throughput * compute_contribution(cur_hit, cur_normal, cur_shape,
                                                   num_shapes, shapes, spheres, meshes,
                                                   vertices, triangles, bvh_nodes, num_lights, lights, camera_position);
            throughput *= kr;
            // we should go to object that it may be reflecting
            cur_ray = normalize(reflect(cur_ray, cur_normal)); // ray reflected from mirror
            Intersection new_intsec = compute_ray_intersection(cur_hit, cur_ray, num_shapes, shapes, spheres,
                                                               meshes, vertices, triangles, bvh_nodes); // check if reflected ray hits something
            if (!new_intsec.found)
            {
                // ray hits nothing, hits background
                c += throughput * background;
                break;
            }
            else
            {
                // reflected ray hits something else
                // current shape is now intersected shape
                cur_shape = new_intsec.shape;
                cur_hit = cur_hit + new_intsec.root * cur_ray;
                cur_normal = compute_normal(new_intsec, cur_hit, vertex_normals);
                if (reflect_num ==0) { //first shape reflection shit
                    reflectShapeId = new_intsec.shape_id;
                }
                reflect_num++;
            }
        }
        else
        {
            // surface has no reflections
            c += throughput * compute_contribution(cur_hit, cur_normal, cur_shape,
                                                   num_shapes, shapes, spheres, meshes, vertices,
                                                   triangles, bvh_nodes, num_lights, lights, camera_position);
            break;
        }
    }
    
    if (c.x < .1 && c.y < .1 && c.z < .1) {
        //calculate shadow color
        c = cur_shape.Kd - float3(.8);
    }
    float4 finalColor = float4(c, 1);
    float finalBrightness = getBrightness(finalColor);
    int curPixelIdx = pixelIdx;
    int shape_id = pixels[pixelIdx].shape_id;
    
    for (int i = 0; i < 4; i++) { //x
        for (int j = 0; j < 4; j++) { //y
            if (tid.x + i < width && tid.y + j < height) {
                curPixelIdx = pixelIdx + i + (width * j); 
                pixels[curPixelIdx].color = finalColor;
                pixels[curPixelIdx].reflect_num = reflect_num;
                if (reflectShapeId != -1) pixels[curPixelIdx].reflect_shape_id = reflectShapeId;
            }
        }
    }
}
[shader("compute")]
[numthreads(64, 1, 1)]
void avg_main(uint3 tid: SV_DispatchThreadID,
                  uniform float3 background,
                  uniform Camera camera,
                  StructuredBuffer<Shape> shapes,
                  uniform int num_shapes,
                  StructuredBuffer<Sphere> spheres,
                  StructuredBuffer<TriangleMesh> meshes,
                  StructuredBuffer<float3> vertices,
                  StructuredBuffer<float3> vertex_normals,
                  StructuredBuffer<uint3> triangles,
                  StructuredBuffer<BVHNode> bvh_nodes,
                  StructuredBuffer<PointLight> lights,
                  uniform int num_lights,
                  uniform int max_depth,
                  RWTexture2D<float4> image, RWStructuredBuffer<PixelInfo> pixels,
                  RWStructuredBuffer<ShapeColors> shape_colors
                ) {
    uint width, height;
    uint shape_id = tid.x;
    if (shape_id >= (uint)num_shapes) return;
    Shape curShape = shapes[shape_id];
    image.GetDimensions(width, height);
    //set variables for this shape
    
    //go over the entire fucking screen hell fucking yeah
    int pixelIdxMax = width * height - 1;
    PixelInfo cur = pixels[0];
    PixelInfo nghbr;
    int curId;
    float curBrightness = getBrightness(cur.color);
    
    //now get thresholds for color separation
    float4 avgColor;
    uint numPixels = 0;
    
    //iterate over every pixel to check for shape pixels
    for (int x = 0; x < width; x += 4) {
        for (int y = 0; y < height; y += 4) {
            curId = y * width + x;
            cur = pixels[curId];
            if (cur.shape_id == shape_id) {
                //get avg value
                if (numPixels == 0) {
                    avgColor = cur.color;
                    pixels[curId].darkestColor = cur.color;
                } else {
                    avgColor += cur.color;
                }
                numPixels++;
                shape_colors[shape_id].darkest_brightness = getBrightness(shape_colors[shape_id].darkest_color);
                curBrightness = getBrightness(cur.color);
                if (curBrightness < shape_colors[shape_id].darkest_brightness || shape_colors[shape_id].darkest_brightness == -1) { //darkest value
                    shape_colors[shape_id].darkest_brightness = curBrightness;
                    shape_colors[shape_id].darkest_color = cur.color;  
                    pixels[curId].darkestColor = cur.color;
                    
                }
                if (curBrightness > shape_colors[shape_id].lightest_brightness || shape_colors[shape_id].lightest_brightness == -1) { //lightest value
                    shape_colors[shape_id].lightest_brightness = curBrightness;
                    shape_colors[shape_id].lightest_color = cur.color;   
                }
            }
        }
    }
    if (numPixels != 0) {
        avgColor /= numPixels;
    }
    if (all(shape_colors[shape_id].darkest_color == float4(.1,.1,.1,2))) {
         shape_colors[shape_id].darkest_color += float4(.1,.1,.1,0);
    }
    float avgBrightness = getBrightness(avgColor);
    //iterate over again to get in betweens
    float medDarkBrightness = avgBrightness; //avg of darks to get medium dark value
    float4 medDarkColor = avgColor;
    float medLightBrightness = avgBrightness; //avg of lights to get med light value
    float4 medLightColor = avgColor;
    float darkPixels = 0;
    float lightPixels = 0;
    for (int x = 0; x < width; x += 4) {
        for (int y = 0; y < height; y += 4) {
            curId = y * width + x;
            cur = pixels[curId];
            if (cur.shape_id == shape_id) {
                curBrightness = getBrightness(cur.color);
                if (curBrightness < avgBrightness) { //dark value
                    if (darkPixels == 0) {
                        medDarkColor = cur.color;
                        darkPixels++;
                    } else {
                        medDarkColor += cur.color;
                        darkPixels++;
                    }
                }
                if (curBrightness > avgBrightness) { //light value
                    if (lightPixels == 0) {
                        medLightColor = cur.color;
                        lightPixels++;
                    } else {
                        medLightColor += cur.color;
                        lightPixels++;
                    }
                }
            }
        }
    }
    if (darkPixels > 0) {
        medDarkColor /= darkPixels;
    }
    if (lightPixels > 0) {
        medLightColor /= lightPixels;
    }
    shape_colors[shape_id].med_dark_color = medDarkColor;
    shape_colors[shape_id].med_light_color = medLightColor;
    shape_colors[shape_id].avg_color = avgColor;
    //all done with getting shape colors :)
    //if (all(shape_colors[shape_id].darkest_color != -1) && all(shape_colors[shape_id].darkest_color < float4(0.1,0.1,0.1,2))) {
    //     shape_colors[shape_id].darkest_color += float4(0.1,0.1,0.1, 0);
    // }
}
[shader("compute")]
[numthreads(8, 8, 1)]
void paint_main(uint2 tid: SV_DispatchThreadID,
                  uniform float3 background,
                  uniform Camera camera,
                  StructuredBuffer<Shape> shapes,
                  uniform int num_shapes,
                  StructuredBuffer<Sphere> spheres,
                  StructuredBuffer<TriangleMesh> meshes,
                  StructuredBuffer<float3> vertices,
                  StructuredBuffer<float3> vertex_normals,
                  StructuredBuffer<uint3> triangles,
                  StructuredBuffer<BVHNode> bvh_nodes,
                  StructuredBuffer<PointLight> lights,
                  uniform int num_lights,
                  uniform int max_depth,
                  RWTexture2D<float4> image, RWStructuredBuffer<PixelInfo> pixels,
                  StructuredBuffer<ShapeColors> shape_colors
                ) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) return;
    if (tid.x % 4 != 0 || tid.y % 4 != 0) {
        return;
    }
    //set our pixels
    uint pixelIdx = tid.y * width + tid.x;
    uint pixelIdxMax = width * height - 1;

    PixelInfo cur = pixels[pixelIdx];
    float4 outputColor = cur.color;
    if (cur.shape_id != -1) {
        ShapeColors shapeColor = shape_colors[cur.shape_id];
        float medDarkBrightness = getBrightness(shapeColor.med_dark_color);
        float medLightBrightness = getBrightness(shapeColor.med_light_color);
        float darkestBrightness = getBrightness(shapeColor.darkest_color);
        float lightestBrightness = getBrightness(shapeColor.lightest_color);
        
        if (cur.reflect_num > 0) { //reflective pixel
            //now sort the pixel into a category
            float4 c = cur.color;
            float b = getBrightness(c);
            ShapeColors reflectShapeColor = shape_colors[cur.reflect_shape_id];
            float reflectDarkestBrightness = getBrightness(reflectShapeColor.darkest_color);
            float reflectLightestBrightness = getBrightness(reflectShapeColor.lightest_color);
            float t = (b - reflectDarkestBrightness) / (reflectLightestBrightness - reflectDarkestBrightness);
            t *= 4;
            t = round(t);
            //0 = darkest, 4 = lightest
            if (t == 0) {
                outputColor = reflectShapeColor.darkest_color * 0.6 + shapeColor.darkest_color * 0.4;
            } else if (t == 1) {
                outputColor = reflectShapeColor.med_dark_color * 0.6 + shapeColor.med_dark_color * 0.4;
            } else if (t == 2) {
                outputColor = reflectShapeColor.avg_color * 0.6 + shapeColor.avg_color * 0.4;
            } else if (t == 3) {
                outputColor = reflectShapeColor.med_light_color * 0.6 + shapeColor.med_light_color * 0.4;
            } else {
                outputColor = reflectShapeColor.lightest_color * 0.6 + shapeColor.lightest_color * 0.4;
            }
            if (cur.reflect_shape_id == -1) {
                outputColor = float4(0,0,1,1);
            }
        } else { //non reflective pixel
            //now get thresholds for color separation
            //now sort the pixel into a category
            float4 c = cur.color;
            float b = getBrightness(c);
            float t = (b - darkestBrightness) / (lightestBrightness - darkestBrightness);
            t *= 10;
            t = round(t);
            //0 = darkest, 1 = dither, 2 = med dark, etc. 7 = lightest
            if (t == 0) {//darkest
                outputColor = shapeColor.darkest_color;
            } else if (t == 1) {//dither dark and medo
                if ((tid.x + tid.y) % 8 == 0) {
                    outputColor = shapeColor.darkest_color;
                } else {
                    outputColor = shapeColor.med_dark_color;
                }
            } else if (t  == 2) {//dither 2 dark and med
                if (tid.x % 8 == 0 && tid.y % 8 == 0) {
                        outputColor = shapeColor.darkest_color;
                } else {
                    outputColor = shapeColor.med_dark_color;
                }
            } else if(t  == 3) {//med color
                outputColor = shapeColor.med_dark_color;
            } else if (t == 4) { //dither 4 med to avg
                if (tid.x % 16 == 0 && tid.y % 16 ==0) {
                    outputColor = shapeColor.med_dark_color;
                } else {
                    outputColor = shapeColor.avg_color;
                }
            } else if (t == 5)  {//avg
                outputColor = shapeColor.avg_color;
            } else if (t == 6)  {//avg
                outputColor = shapeColor.avg_color;
            } else if (t == 7) {//avg
                outputColor = shapeColor.avg_color;
            } else if (t == 8) {//med light
                outputColor = shapeColor.med_light_color;
            } else if (t == 9) {//med light
                outputColor = shapeColor.lightest_color;
            } else if (t == 10) { //lightest
                outputColor = shapeColor.lightest_color;
                //outputColor = float4(0, 1, 0, 1);
            }
            //outputColor = float4(0, 0, 1, 1);
        
            
        }
        
    }
    PixelInfo nghbr;
    ShapeColors nghbrShape;
    if (all(cur.darkestColor < float4(0.1,0.1,0.1,2))) {
        pixels[pixelIdx].darkestColor += float4(.1, 0.2, 0.1, 0);
    }
    if (tid.x + 4 < width) {
            nghbr = pixels[pixelIdx + 4];
            if (nghbr.shape_id != cur.shape_id && nghbr.z < cur.z) { //obj is different and closer
                nghbrShape = shape_colors[nghbr.shape_id];
                outputColor = nghbrShape.darkest_color;
                //outputColor = nghbr.color / 2;
                //outputColor = nghbr.darkestColor;
            }
    }
    if (tid.x - 4 >= 0 && tid.x - 4 < width) {
            nghbr = pixels[pixelIdx - 4];
            if (nghbr.shape_id != cur.shape_id && nghbr.z < cur.z) { //obj is different and closer
                nghbrShape = shape_colors[nghbr.shape_id];
                outputColor = nghbrShape.darkest_color;
                //outputColor = nghbr.color / 2;
                //outputColor = float4(0, 0, 1, 1);
            }
    }
    if (tid.y + 4 < height) {
        nghbr = pixels[pixelIdx + width * 4];
        if (nghbr.shape_id != cur.shape_id && nghbr.z < cur.z) { //obj is different and closer
            nghbrShape = shape_colors[nghbr.shape_id];
            outputColor = nghbrShape.darkest_color;
            //outputColor = float4(0, 0, 1, 1);
        }
    }
    if (tid.y - 4 >= 0 && tid.y - 4 < height) { //uint will wrap around
        nghbr = pixels[pixelIdx - width * 4];
        if (nghbr.shape_id != cur.shape_id && nghbr.z < cur.z) { //obj is different and closer
            nghbrShape = shape_colors[nghbr.shape_id];
            outputColor = nghbrShape.darkest_color;
            //outputColor = nghbr.color / 2;
            //outputColor = float4(0, 0, 1, 1);
        }
    }

    
    if (all(outputColor < float4(0.1, 0.1, 0.1, 2))) {
      
        outputColor += float4(0.1, 0.1, 0.1, 0);
    }
    
    //outlines, check all 4 sides
    //paint color
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            if (tid.x + i < width && tid.y + j < height) {
                image[uint2(tid.x + i, tid.y + j)] = outputColor;
            }
        }
    }

}
float getBrightness(float4 color) {
    float brightness = color.x + color.y + color.z;
    brightness /= 3;
    return brightness;
}
struct PixelInfo {
    float4 color; //what color it is
    int shape_id; //for checking if a pixel belongs to the same shape, -1 for no shape
    int reflect_num; //for checking how many times it's been reflected
    int reflect_shape_id; //check what the first object reflected is
    float z; //the z value of the object being shaded 
    float4 darkestColor; //darkest value of the object
    __init(int _shape_id, int _reflect_shape_id) {
        shape_id = _shape_id;
        reflect_shape_id = _reflect_shape_id;
    }
}
struct ShapeColors {
    Shape shape; //what shape is it
    float4 avg_color;
    float4 darkest_color;
    float4 med_dark_color;
    float4 med_light_color;
    float4 lightest_color;
    int shape_id;
    uint num_pixels;
    float darkest_brightness;
    float lightest_brightness;

    __init(float4 _avg_color, float _darkest_brightness, float _lightest_brightness, uint _num_pixels) {
        avg_color = _avg_color;
        darkest_brightness = _darkest_brightness;
        lightest_brightness = _lightest_brightness;
        num_pixels = _num_pixels;
    }

}
// normal needs to be set differently between triangles and spheres
// find the normal in object space then transform it into world
float3 compute_normal(Intersection intsec, float3 hit, StructuredBuffer<float3> vertex_normals)
{
    Shape s = intsec.shape;
    float3 n;
    if (s.type == ShapeType.Sphere)
        n = normalize(xform_vec(transpose(s.world_to_obj),
                                normalize(xform_pt(s.world_to_obj, hit) - intsec.sphere.center)));

    if (intsec.shape.type == ShapeType.TriangleMesh)
    {
        float b0 = intsec.barycentric.x;
        float b1 = intsec.barycentric.y;
        float b2 = intsec.barycentric.z;
        float3 n0 = vertex_normals[intsec.tri.x];
        float3 n1 = vertex_normals[intsec.tri.y];
        float3 n2 = vertex_normals[intsec.tri.z];
        n = normalize(xform_vec(transpose(s.world_to_obj), normalize(b0 * n0 + b1 * n1 + b2 * n2)));
    }
    return n;
}

// assumes dir and o are in world space.
float ray_sphere_root(Shape shape, Sphere s, float3 dir, float3 o = float3(0, 0, 0))
{
    dir = xform_vec(shape.world_to_obj, dir);
    o = xform_pt(shape.world_to_obj, o);
    float3 xc = s.center;

    float a = pow(dir.x, 2) + pow(dir.y, 2) + pow(dir.z, 2);
    float b = 2 * ((dir.x * o.x - dir.x * xc.x) + (dir.y * o.y - dir.y * xc.y) + (dir.z * o.z - dir.z * xc.z));
    float c = (pow(o.x, 2) + pow(o.y, 2) + pow(o.z, 2)) -
              (2 * (xc.x * o.x + xc.y * o.y + xc.z * o.z)) +
              (pow(xc.x, 2) + pow(xc.y, 2) + pow(xc.z, 2)) - pow(s.radius, 2);
    float2 t = float2(-1, -1);
    float root = -1;
    if (solve_quadratic(a, b, c, t))
    {
        // need smallest positive! root
        if (t.y < 0 && t.x >= 0) root = t.x;
        if (t.x < 0 && t.y >= 0) root = t.y;

        if (t.x <= t.y && t.x > 0) root = t.x;
        if (t.y <= t.x && t.y > 0) root = t.y;
    }
    return root;
}

// creates an intersection struct for the closest shape.
// assumes o (origin) and d (direction) are in world space.
Intersection compute_ray_intersection(float3 o, float3 d, float num_shapes,
                                      StructuredBuffer<Shape> shapes,
                                      StructuredBuffer<Sphere> spheres,
                                      StructuredBuffer<TriangleMesh> meshes,
                                      StructuredBuffer<float3> vertices,
                                      StructuredBuffer<uint3> faces,
                                      StructuredBuffer<BVHNode> nodes)
{
    float minZ = float.maxValue;
    Intersection intersection = { false };

    for (int i = 0; i < num_shapes; i++)
    {
        Shape shape = shapes[i];
        int shape_id = i;
        if (shape.type == ShapeType.Sphere)
        {
            Sphere s = spheres[shape.index];

            float root = ray_sphere_root(shape, s, d, o);
            if (root >= minZ || root < EPSILON) continue;

            minZ = root;
            intersection = {
                true,
                shape,
                root,
                s,
                shape_id
            };
        }
        if (shape.type == ShapeType.TriangleMesh)
        {

            TriangleMesh mesh = meshes[shape.index];
            // implement BVH
            BVHNode root_node = nodes[mesh.bvh_root_index];
            int k = mesh.bvh_root_index;
            BVHNode curNode = root_node;
            while (k < root_node.next_index)
            {
                if (intersect_aabb(curNode.bbox_min, 
                                    curNode.bbox_max, 
                                    xform_pt(shape.world_to_obj, o), xform_vec(shape.world_to_obj, d), EPSILON, float.maxValue))
                {
                    if (curNode.is_leaf)
                    {
                        for (int j = curNode.triangle_begin; j < curNode.triangle_end; j++)
                        {
                            uint3 tri = faces[j] + mesh.vertex_offset;
                            float3 p0 = xform_pt(shape.obj_to_world, vertices[tri.x]);
                            float3 p1 = xform_pt(shape.obj_to_world, vertices[tri.y]);
                            float3 p2 = xform_pt(shape.obj_to_world, vertices[tri.z]);
                            float3 b;
                            float t;
                            if (intersect_tri(p0, p1, p2, o, d, EPSILON, minZ, b, t) && t < minZ)
                            {
                                minZ = t;
                                intersection = {
                                    true,
                                    shape,
                                    t,
                                    mesh,
                                    tri,
                                    b,
                                    shape_id
                                };
                            }
                        }
                    }
                    k++;
                    curNode = nodes[k];
                } 
                else
                {
                    k = curNode.next_index;
                    curNode = nodes[k];
                }
            }
                
        }
    }
    return intersection;
}

float3 compute_contribution(float3 o, float3 n, Shape s,
                            float num_shapes, StructuredBuffer<Shape> shapes,
                            StructuredBuffer<Sphere> spheres, StructuredBuffer<TriangleMesh> meshes,
                            StructuredBuffer<float3> vertices, StructuredBuffer<uint3> faces, StructuredBuffer<BVHNode> nodes,
                            float num_lights, StructuredBuffer<PointLight> lights, float3 camera_position)
{
    float3 c = float3(0);
    for (int i = 0; i < num_lights; i++)
        c += compute_light(o, n, s, num_shapes, shapes, spheres, meshes, vertices, faces, nodes, lights[i], camera_position);
    return c;
}

float3 compute_light(float3 o, float3 n, Shape s,
                     float num_shapes, StructuredBuffer<Shape> shapes,
                     StructuredBuffer<Sphere> spheres, StructuredBuffer<TriangleMesh> meshes,
                     StructuredBuffer<float3> vertices, StructuredBuffer<uint3> faces, 
                     StructuredBuffer<BVHNode> nodes, PointLight light, float3 camera_position)
{
    float3 kd = s.Kd;
    float3 dir = normalize(light.position - o);
    float tmax = length(light.position - o);
    Intersection intsec = compute_ray_intersection(o, dir, num_shapes, shapes, spheres,
                                                   meshes, vertices, faces, nodes);
    /* for each shape, is it visible to the camera
     for this shape, for each light, how is the light affecting the shape
     for this light, for each shape, is the light getting blocked
     if the light is not blocked, and if the surface
     is reflective enough, then trace a ray in the mirror reflection direction
     and calculate the color based on if you intersect something else
    */
    
    if (intsec.found && intsec.root < tmax && intsec.root > EPSILON) {
        //calculate shadow color
        return float3(0);
        float3 shadowColor = kd - float3(100);
        return shadowColor;
    }

    //specular shit
    //mirror reflection vector lmfaoo what am i doing
    float3 l = normalize(dir);
    float3 r = reflect(-1, n);
    float3 v = normalize(camera_position - o);
    //this should be defined by object later on, for now setting Ks to 0.5, e to 0.7
    float3 ks = float3(0.1, 0.1, 0.1);
    float e = 0.4;
    float3 E = 2;
    float3 cs = 0;

    if (dot(n, l) > 0.7) { //specular reflection
        cs = ks * E * pow(max(dot(r, v), 0), e);
    }
    //float3 ca = 0.05 * kd; //not detecting certain parts of shadow, ignore
    
    float3 cd = kd * (light.intensity / (pow(tmax, 2))) * max(0, dot(n, normalize(dir)));
    return cd;
}

struct Intersection
{
    bool found;
    Shape shape;
    float root;
    Sphere sphere;
    TriangleMesh mesh;
    uint3 tri;
    float3 barycentric;
    int shape_id; //to compare shapes T-T

    __init(bool _found)
    {
        found = _found;
    }

    __init(bool _found, Shape _shape, float _root, Sphere _sphere, int _shape_id)
    {
        found = _found;
        shape = _shape;
        root = _root;
        sphere = _sphere;
        shape_id = _shape_id;
    }

    __init(bool _found, Shape _shape, float _root, TriangleMesh _mesh, uint3 _tri, float3 _barycentric, int _shape_id)
    {
        found = _found;
        shape = _shape;
        root = _root;
        mesh = _mesh;
        tri = _tri;
        barycentric = _barycentric;
        shape_id = _shape_id;
    }
}
                    
