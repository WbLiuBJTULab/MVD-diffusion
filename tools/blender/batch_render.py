"""Batch-render exported .ply point clouds through Blender + PCV (GUI-mode automation).

Walks a ply_export tree (output/ply_export/<method>/<category>/*.ply), groups
files by (method, category), picks the per-category .blend scene template, and
invokes one Blender process per group running render_ply_pcv.py.

PCV renders via OpenGL offscreen buffers, so Blender must run in GUI mode (no
--background); the window opens and closes by itself for each group.

Typical usage:
    python tools/blender/batch_render.py \
        --src output/ply_export --out output/ply_render
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

DEFAULT_BLENDER = r'C:\Program Files\Blender Foundation\Blender 2.81\blender.exe'
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RENDER_SCRIPT = os.path.join(SCRIPT_DIR, 'render_ply_pcv.py')

# historical template file names (including the original 'vassel' typo)
TEMPLATE_ALIASES = {'vessel': 'vassel_view.blend'}


def find_template(templates_dir, category):
    candidates = ['%s_view.blend' % category, TEMPLATE_ALIASES.get(category, '')]
    for cand in candidates:
        if cand:
            path = os.path.join(templates_dir, cand)
            if os.path.exists(path):
                return path
    return None


def collect_jobs(src, categories):
    """Group ply files by (relative parent dir, category)."""
    groups = {}
    for root, _, files in os.walk(src):
        for fn in sorted(files):
            if not fn.lower().endswith('.ply'):
                continue
            category = fn.split('_')[0]
            if categories and category not in categories:
                continue
            rel = os.path.relpath(root, src)
            groups.setdefault((rel, category), []).append(
                os.path.join(root, fn))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--src', default=os.path.join('output', 'ply_export'))
    parser.add_argument('--out', default=os.path.join('output', 'ply_render'))
    parser.add_argument('--templates', default=os.path.join(SCRIPT_DIR, 'templates'))
    parser.add_argument('--blender', default=DEFAULT_BLENDER)
    parser.add_argument('--categories', help='comma list, default: all found')
    parser.add_argument('--object', default='',
                        help='PCV carrier object name inside the template')
    parser.add_argument('--no-quit', action='store_true',
                        help='keep the Blender window open (debugging)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    categories = set(args.categories.split(',')) if args.categories else None
    groups = collect_jobs(args.src, categories)
    if not groups:
        print('no .ply files found under %s' % args.src)
        return

    for (rel, category), plys in sorted(groups.items()):
        template = find_template(args.templates, category)
        if template is None:
            print('[skip] no template for category "%s" in %s'
                  % (category, args.templates))
            continue
        outdir = os.path.join(args.out, rel)
        jobs = [{'ply': os.path.abspath(p),
                 'name': os.path.splitext(os.path.basename(p))[0] + '_render'}
                for p in plys]
        print('[%s] %s: %d ply(s) -> %s' % (rel, category, len(jobs), outdir))
        if args.dry_run:
            continue

        os.makedirs(outdir, exist_ok=True)
        fd, list_path = tempfile.mkstemp(suffix='.json', prefix='pcv_jobs_')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(jobs, f)
            cmd = [args.blender, template, '--python', RENDER_SCRIPT, '--',
                   '--list', list_path, '--outdir', os.path.abspath(outdir)]
            if args.object:
                cmd += ['--object', args.object]
            if args.no_quit:
                cmd += ['--no-quit']
            subprocess.run(cmd, check=True)
        finally:
            os.unlink(list_path)

    print('all groups done.')


if __name__ == '__main__':
    main()
