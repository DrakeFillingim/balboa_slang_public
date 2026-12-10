import slangpy as spy
import device
import buffer
import window
import math
import time
import statistics
import numpy as np
import image
from PIL import Image
import os
from . import hw3_scene
import json

SPHERE = 0
BOX = 1

def hw3_1(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_1.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    with open(args.scene) as f:
        scene = json.load(f)

    background = scene.get('background', (0.5, 0.5, 0.5))

    spheres = [
        {'center': obj['center'], 'radius': obj['radius']}
        for obj in scene['objects']
        if obj['type'] == 'sphere'
    ]

    bindings = {
        'background': spy.float3(background),
        'spheres': buffer.create_structured_buffer(
            slang_device, compute_shader.module.Sphere, spheres),
        'num_spheres': len(spheres)
    }

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render)
    else:
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

def hw3_2(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_2.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, _, _ = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device)

    def render(command_encoder, bindings, img):
        # Launch the kernel 
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render)
    else:
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

def hw3_3(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_3.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, _, _ = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device)

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render)
    else:
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

def hw3_4(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_4.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, scene, shapes = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device)

    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = hw3_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            hw3_scene.get_transformation(camera, t)

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                         compute_shader.module, slang_device)
        return bindings

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        t = args.time % duration if \
            hasattr(args, 'time') and duration > 0 else 0.0
        update(t, bindings)
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

def hw3_5(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_5.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, scene, shapes = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device)

    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = hw3_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            hw3_scene.get_transformation(camera, t)

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                         compute_shader.module, slang_device)
        return bindings

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        t = args.time % duration if \
            hasattr(args, 'time') and duration > 0 else 0.0
        update(t, bindings)
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

def hw3_6(args):
    final_project(args)
    return
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'hw3/hw3_6.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    print(type(compute_shader.module))

    bindings, scene, shapes = hw3_scene.upload_scene(
        args.scene, compute_shader.module, slang_device, use_bvh=True)

    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = hw3_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            hw3_scene.get_transformation(camera, t)

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                         compute_shader.module, slang_device)
        return bindings

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        t = args.time % duration if \
            hasattr(args, 'time') and duration > 0 else 0.0
        update(t, bindings)
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        image.save_png(args.output, img.to_numpy())

#this is a monstrocity of a host code
#radius of spheres pull from scene file, everything else is overwritten here :(
def final_project(args):
    width = 600
    height = 600

    slang_device = spy.create_device()
    # integrate: num_bodies, bodies, dt
    # detect_collision: bodies, colliders, num_bodies
    # solve_constraint: num_bodies, bodies
    # update_velocity: bodies, num_bodies, dt
    integrate_shader = device.load_compute_shader(slang_device, 'hw3/hw3_physics.slang', 'integrate')
    detect_shader = device.load_compute_shader(slang_device, 'hw3/hw3_physics.slang', 'detect_collision')
    solve_shader = device.load_compute_shader(slang_device, 'hw3/hw3_physics.slang', 'solve_constraint')
    update_shader = device.load_compute_shader(slang_device, 'hw3/hw3_physics.slang', 'update_velocity')
    restitution_shader = device.load_compute_shader(slang_device, 'hw3/hw3_physics.slang', 'solve_velocity')
    render_shader = device.load_compute_shader(slang_device, 'hw3/hw3_6.slang')
    img = buffer.create_texture_2d(slang_device, width, height)

    dt = 1.0 / 60

    positions = [
        [0, -1010, -5.0],
        [7, 0, 10],
        [100, -.8, 10],
        [-8, 5.85, 10.8]
    ]
    radi = [
        1000, 1, 1, 1
    ]
    velocities = [
        [0, 0, 0],
        [0, 0, 0],
        [-15, 0, 0],
        [0, 0, 0]
    ]
    orientation = [
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 1],
        [0, 0, 0, 1]
    ]
    angular_velocities = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0]
    ]
    inverse_masses = [
        .001, 1, 1, .001
    ]

    # spheres = [
    #     {'center': positions[i], 'radius': radi[i]} for i in range(len(positions))
    # ]
    # gpu_spheres = buffer.create_structured_buffer(slang_device, render_shader.module.Sphere, spheres)
    bindings, scene, shapes = hw3_scene.upload_scene(
            args.scene, render_shader.module, slang_device, use_bvh=True)
    bindings['shapes'] = buffer.create_structured_buffer(
                slang_device, render_shader.module.Shape, shapes)

    def sphere_inertia(mass, radius):
        c = 2.0 / 5
        return [
            [c * mass * (radius ** 2), 0, 0],
            [0, c * mass * (radius ** 2), 0],
            [0, 0, c * mass * (radius ** 2)]
        ]

    def box_inertia(m, d):
        c = 1.0/12
        return [
            [c * m * (d[1] * d[1] + d[2] * d[2]), 0, 0],
            [0, c * m * (d[0] * d[0] + d[2] * d[2]), 0],
            [0, 0, c * m * (d[0] * d[0] + d[1] * d[1])]
        ]

    rigidbodies = [
        {'old_position' : positions[i], 'position' : positions[i], 'velocity' : velocities[i],
         'old_orientation' : orientation[i], 'orientation' : orientation[i], 'angular_velocity' : angular_velocities[i],
         'inverse_mass' : inverse_masses[i], 'inverse_moment_of_inertia' : np.linalg.inv(sphere_inertia(1.0 / inverse_masses[i], radi[i])),
         'collider_start' : i, 'collider_end' : i+1}
         for i in range(len(positions))
    ]
    rigidbodies[1]['inverse_moment_of_inertia'] = np.linalg.inv(box_inertia(1.0/inverse_masses[1], [.7, .7, .7]))

    primitive_colliders = [
        {'type' : SPHERE, 'position' : [0,0,0], 'orientation' : orientation[i],
         'params' : spy.float3(radi[i], 0, 0)} for i in range(len(positions))
    ]
    primitive_colliders[1] = {'type' : BOX, 'position' : [0,0,0], 'orientation' : orientation[1],
                              'params' : spy.float3(0.5, 0.5, 0.5)}

    num_bodies = len(rigidbodies)
    bodies = buffer.create_structured_buffer(slang_device, integrate_shader.module.Rigidbody, rigidbodies)

    colliders = buffer.create_structured_buffer(slang_device, integrate_shader.module.PrimitiveCollider, primitive_colliders)

    collision_data = [
        {'valid' : False, 'r1' : -1, 'r2' : -1, 'point' : spy.float3(0,0,0),
         'normal' : spy.float3(0,0,0), 'depth' : 0} for i in range(num_bodies)
    ]
    num_collisions = len(collision_data)
    contact_data = buffer.create_structured_buffer(slang_device, integrate_shader.module.ContactData, collision_data)

    iterations = 10

    def render(command_encoder, frame_vars, img):
            integrate_shader.kernel.dispatch(
                thread_count=[num_bodies, 1, 1],
                command_encoder=command_encoder,
                num_bodies=num_bodies,
                bodies=bodies, dt=dt
            )
            command_encoder.global_barrier()
            detect_shader.kernel.dispatch(
                thread_count = [num_bodies, 1, 1],
                command_encoder=command_encoder,
                num_bodies=num_bodies,
                bodies=bodies, colliders=colliders,
                collisions=contact_data, num_collisions=num_collisions
            )
            command_encoder.global_barrier()
            for _ in range(iterations):
                solve_shader.kernel.dispatch(
                    thread_count = [num_bodies, 1, 1],
                    command_encoder=command_encoder,
                    num_bodies=num_bodies,
                    bodies=bodies, collisions=contact_data
                )
                command_encoder.global_barrier()
            update_shader.kernel.dispatch(
                thread_count = [num_bodies, 1, 1],
                command_encoder=command_encoder,
                num_bodies=num_bodies,
                bodies=bodies, dt=dt,
                shapes=bindings['shapes']
            )
            command_encoder.global_barrier()
            restitution_shader.kernel.dispatch(
                thread_count = [num_bodies, 1, 1],
                command_encoder=command_encoder,
                num_bodies=num_bodies,
                bodies=bodies, dt=dt,
                collisions=contact_data
            )
            command_encoder.global_barrier()
            render_shader.kernel.dispatch(
                thread_count = [width, height, 1],
                command_encoder=command_encoder,
                image=img, **bindings
            )
    
    if args.output == None:
            app = window.App(slang_device, img)
            app.run({}, render)