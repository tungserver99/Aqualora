"""Shared paths, settings and small helpers."""
import hashlib
import json
import os
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
WORK = Path(os.environ.get('AQUALORA_WORK', CODE.parent / 'work')).resolve()
DATA = WORK / 'data' / 'distillation'  # teacher-generated RGB data only
MODELS = WORK / 'models'
DEPS = WORK / 'deps'
STEPS = 12500
N_TEST = 1000
N_TRAIN = 5000
BATCH, LR, CHECK_EVERY, SEED = 4, 1e-4, 1250, 0
STUDENTS = ('sd14', 'sana', 'bksdm', 'janus')
MODES = ('full', 'r32', 'r16', 'r4')
RUNS = WORK / 'runs'
RESULTS = WORK / 'results'
NAMES = {'sd14': 'SD1.4', 'janus': 'Janus-Pro-1B', 'bksdm': 'BK-SDM-Small', 'sana': 'SANA-0.6B-512'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8'); tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def image_name(i):
    return f'sample_{i:06d}.png'


def load_images(folder, ids, size=512):
    """Load RGB PNGs with the same resize and [-1, 1] transform as the source harness."""
    import numpy as np
    import torch
    from PIL import Image

    out = []
    for i in ids:
        with Image.open(Path(folder) / image_name(i)) as im:
            im = im.convert('RGB')
            if size and im.size != (size, size):
                im = im.resize((size, size), Image.Resampling.LANCZOS)
            out.append(torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1).float() / 127.5 - 1)
    return torch.stack(out).cuda()


def log(message):
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {message}', flush=True)


def prompts():
    return read(DATA / 'assets/prompts.json')


def rank_of(mode):
    return None if mode == 'full' else int(mode[1:])


def run_dir(student, mode):
    return RUNS / student / mode


def policy():
    import torch
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def finite(name, value):
    import torch
    if not torch.isfinite(value).all():
        raise RuntimeError('Nonfinite ' + name)


def save_pngs(images, folder, ids):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    for image, i in zip(images, ids):
        p = folder / image_name(i); tmp = p.with_suffix('.partial.png'); image.save(tmp); tmp.replace(p)


def manifest(folder, rows):
    folder = Path(folder)
    items = [{'file_name': image_name(i), 'image_id': r['image_id'], 'caption_id': r['caption_id'],
              'text': r['text'], 'sha256': sha(folder / image_name(i))} for i, r in enumerate(rows)]
    write(folder / 'image_hashes.json', items)
    return items


def complete(folder, n):
    folder = Path(folder); manifest = folder / 'image_hashes.json'
    if not manifest.is_file():
        return False
    items = read(manifest)
    if len(items) != n:
        return False
    for row in items:
        path = folder / row['file_name']
        if not path.is_file() or sha(path) != row.get('sha256'):
            return False
    return True


def trusted_image_hashes(folder):
    folder = Path(folder); manifest = folder / 'image_hashes.json'
    if not manifest.is_file():
        return {}
    return {row['file_name']: row.get('sha256') for row in read(manifest)}
