"""Render a batch of PLY point clouds with the PCV addon. Runs INSIDE Blender.

Usage (driven by batch_render.py, or by hand):
    blender.exe <template.blend> --python render_ply_pcv.py -- \
        --list jobs.json --outdir <dir> [--object NAME] [--no-quit]

jobs.json: [{"ply": "abs/path.ply", "name": "chair_gt_0338_render"}, ...]
Each job renders <outdir>/<name>_001.png (PCV appends the frame number).

GUI mode is required: PCV renders through OpenGL offscreen buffers
(gpu/bgl), which do not exist under `blender --background`. The Blender
window is driven automatically and closes itself unless --no-quit is given.
All camera / point-size / shading settings come from the opened .blend
template and are left untouched.
"""
import argparse
import json
import os
import sys

import bpy

from space_view3d_point_cloud_visualizer import PCVControl, PCVManager


def parse_args():
    argv = sys.argv
    argv = argv[argv.index('--') + 1:] if '--' in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument('--list', required=True, help='json job list')
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--object', default='',
                        help='name of the PCV carrier object in the template')
    parser.add_argument('--no-quit', action='store_true')
    return parser.parse_args(argv)


def find_pcv_object(name):
    if name:
        return bpy.data.objects[name]
    fallback = None
    for o in bpy.data.objects:
        if o.point_cloud_visualizer.filepath:
            # the object that was used in the last manual session
            return o
        if fallback is None and o.type == 'MESH':
            fallback = o
    if fallback is None:
        fallback = bpy.context.view_layer.objects.active
    if fallback is None:
        raise RuntimeError('no object available to carry the point cloud')
    return fallback


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    with open(args.list, 'r', encoding='utf-8') as f:
        jobs = json.load(f)

    o = find_pcv_object(args.object)
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o

    ctrl = PCVControl(o)
    pcv = o.point_cloud_visualizer
    bpy.context.scene.frame_current = 1

    ok, failed = 0, []
    for job in jobs:
        ply, name = job['ply'], job['name']
        try:
            ctrl.reset()  # drop the previous cloud; no-op on first job
            r = bpy.ops.point_cloud_visualizer.load_ply_to_cache(filepath=ply)
            if 'FINISHED' not in r:
                raise RuntimeError('load_ply_to_cache returned %s' % r)
            # load_ply_to_cache marks the cache ready but not drawable; the
            # render operator polls for draw=True.
            PCVManager.cache[pcv.uuid]['draw'] = True
            pcv.render_path = os.path.join(args.outdir, name + '.png')
            r = bpy.ops.point_cloud_visualizer.render()
            if 'FINISHED' not in r:
                raise RuntimeError('render returned %s' % r)
            ok += 1
            print('[pcv-render] OK %s' % name)
        except Exception as e:
            failed.append(ply)
            print('[pcv-render] FAIL %s: %s' % (ply, e))

    print('[pcv-render] done: %d ok, %d failed' % (ok, len(failed)))
    if failed:
        print('[pcv-render] failed jobs: %s' % json.dumps(failed))
    if not args.no_quit:
        bpy.ops.wm.quit_blender()


main()
