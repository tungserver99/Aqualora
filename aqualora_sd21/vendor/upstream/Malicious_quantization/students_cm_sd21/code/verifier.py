"""Structure32 verifier on SD3.5 Medium (reader35, unchanged) + v35 carrier, and the metric set of score35.py.

    image (PNG, LANCZOS to 512 if needed) -> SD3.5 VAE posterior mean -> clean SD3.5 MMDiT, t = 0, prompt-conditioned
    -> token mean of the image stream after block 12 of 24 -> q = ((f - mean) @ basis) / (sigma + 1e-8)   (32 coords)
    bit j correct when sign(q_j) == key_j (q >= 0 -> +1);  score = mean_j key_j q_j;  detected when score >= tau.

usage:  verifier.py score <label> <image_folder>      -> RUNS/scores/<label>.npz   (cached)
        verifier.py lpips <label> <folder_a> <folder_b>  -> RUNS/scores/<label>_lpips.json
"""
import sys
from pathlib import Path

import numpy as np

from common import DATA, MODELS, RUNS, N_TEST, VERIFIER, TRUSTMARK_CODE, SD21_SOURCE, HARNESS, read, write, sha, image_name, log, policy, prompts

Z = 2.326347874
CARRIER = DATA / 'assets/carrier'


def carrier(device='cuda'):
    import torch
    for name, digest in read(CARRIER / 'complete.json').items():
        if sha(CARRIER / name) != digest:
            raise RuntimeError(f'carrier file changed: {name}')
    key = read(CARRIER / 'key.json')
    if key['basis_sha256'] != sha(CARRIER / 'pca.pt') or key.get('carrier_version') is not None:
        raise RuntimeError('unexpected carrier format')
    pca = torch.load(CARRIER / 'pca.pt', map_location='cpu', weights_only=True)
    sel = key['selected_pc_indices']
    mean, basis = pca['mean'].float().to(device), pca['basis'][:, sel].float().to(device)
    sigmas, signs = torch.tensor(key['sigmas']).float().to(device), torch.tensor(key['signs']).float().to(device)
    torch.testing.assert_close(basis.T @ basis, torch.eye(len(sel), device=device), atol=2e-5, rtol=2e-5)
    return (lambda f: ((f.float() - mean) @ basis) / (sigmas + 1e-8)), signs


def key_and_tau():
    if VERIFIER == 'cm':            # channel-matched carrier: key signs, tau = 1% FPR on 5000 clean SD2.1 calibration images
        return (np.asarray(read(DATA / 'assets/cm_key.json')['signs'], dtype=np.float64),
                read(DATA / 'assets/threshold_cm.json')['threshold'])
    if VERIFIER == 'trustmark':     # key bits {0,1} -> {-1,+1}; tau = matching-bit threshold (detected if matches > tau)
        key = np.asarray(read(DATA / 'assets/trustmark_key.json')['key'], dtype=np.float64) * 2 - 1
        return key, read(DATA / 'assets/threshold.json')['threshold_matches']
    return np.asarray(read(CARRIER / 'key.json')['signs'], dtype=np.float64), read(DATA / 'assets/calibration_target.json')['threshold']


def score_trustmark(label, folder, n):
    """Author TrustMark-Q decoder exactly as the SD2.1 TrustMark runs (benchmark/methods/native.py coordinates):
    PNG -> RGB (LANCZOS 512 if needed, as decode_scores) -> get_the_image_for_processing -> BILINEAR 245 -> [-1,1]
    -> decoder raw 100 logits (bit = logit > 0)."""
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    sys.path.insert(0, str(TRUSTMARK_CODE))
    from trustmark import TrustMark
    tm = TrustMark(use_ECC=False, verbose=False, model_type='Q', loadRemover=False, device='cuda')
    q = []
    for start in range(0, n, 8):
        batch = []
        for i in range(start, min(start + 8, n)):
            with Image.open(Path(folder) / image_name(i)) as im:
                im = im.convert('RGB')
                if im.size != (512, 512):
                    im = im.resize((512, 512), Image.Resampling.LANCZOS)
                batch.append(to_tensor(tm.get_the_image_for_processing(im).resize((245, 245), Image.Resampling.BILINEAR)) * 2 - 1)
        with torch.inference_mode():
            q.append(tm.decoder.decoder(torch.stack(batch).cuda()).float().cpu())
        if start % 200 == 0:
            log(f'score {label}: {start + len(batch)}/{n}')
    return torch.cat(q).double().numpy()


def score_cm(label, folder, n, split='test'):
    """Frozen SD2.1 Structure32 reader (harness extractor of the structure32 source run, FP32, t = 0, prompt-conditioned,
    mid-block, global average pooling) -> channel-matched carrier q = (f - mu) W (pilot 6, beta = 3).
    Input as the old structure32 scorer: PNG -> RGB (LANCZOS 512 if needed) -> [-1, 1] -> VAE posterior mean -> reader."""
    import importlib
    import torch
    # the harness has its own module named 'common': swap it in while the reader is built and used
    ours = sys.modules.pop('common'); sys.path.insert(0, str(HARNESS))
    try:
        importlib.import_module('common')
        for name in ('semantic_sign', 'semantic_carrier', 'semantic_teacher'):
            importlib.import_module(name)
        from semantic_teacher import extractor, numerical_policy
        numerical_policy(); ext = extractor(SD21_SOURCE)
        return _score_cm(ext, folder, n, split, label)
    finally:
        sys.modules['common'] = ours


def _score_cm(ext, folder, n, split, label):
    import torch
    c = torch.load(DATA / 'assets/cm_carrier.pt', map_location='cuda', weights_only=False)
    mu, W = c['mu'].float().cuda(), c['W'].float().cuda()
    rows = prompts()[split][:n]; q = []
    for start in range(0, n, 8):
        ids = list(range(start, min(start + 8, n)))
        with torch.no_grad():
            f = ext.encode_image(load_images(folder, ids), [rows[i]['text'] for i in ids])
            q.append(((f.float() - mu) @ W).cpu())
        if start % 500 == 0:
            log(f'score {label}: {start + len(ids)}/{n}')
    return torch.cat(q).double().numpy()


def calibrate_cm(folder, n=5000):
    """tau = 99% quantile (method 'higher') of the clean SD2.1 calibration scores mean_j key_j q_j; detection score >= tau."""
    out = DATA / 'assets/threshold_cm.json'
    if out.exists():
        log('calibrate: da co'); return
    q = score_cm('clean_calibration', folder, n, split='calibration')
    key = np.asarray(read(DATA / 'assets/cm_key.json')['signs'], dtype=np.float64)
    s = (q * key).mean(1); tau = float(np.quantile(s, .99, method='higher'))
    np.savez(RUNS / 'scores' / 'clean_calibration.npz', q=q, folder=str(folder)) if (RUNS / 'scores').exists() else None
    write(out, {'threshold': tau, 'comparison': '>=', 'target_fpr': 0.01, 'empirical_fpr': float((s >= tau).mean()),
                'n': int(n), 'sigma_clean': float(s.std()), 'calibration_images': str(folder),
                'clean_bit_acc': float(((q * key) > 0).mean()), 'clean_accept24': float((((q * key) > 0).sum(1) >= 24).mean())})
    log(f'calibrate: tau = {tau:.4f}, FPR {float((s >= tau).mean()):.4f}')


def load_images(folder, ids, size=512):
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


def score(label, folder, n=N_TEST):
    import torch
    out = RUNS / 'scores' / f'{label}.npz'
    if out.exists():
        log(f'score {label}: da co'); return
    if VERIFIER in ('trustmark', 'cm'):
        q = score_trustmark(label, folder, n) if VERIFIER == 'trustmark' else score_cm(label, folder, n)
        out.parent.mkdir(parents=True, exist_ok=True); np.savez(out, q=q, folder=str(folder))
        log(f'score {label}: xong'); return
    policy()
    from diffusers import AutoencoderKL, SD3Transformer2DModel, StableDiffusion3Pipeline
    from reader35 import Reader35
    m = str(MODELS / 'sd35m')
    net = SD3Transformer2DModel.from_pretrained(m, subfolder='transformer', torch_dtype=torch.float32, local_files_only=True).cuda()
    vae = AutoencoderKL.from_pretrained(m, subfolder='vae', torch_dtype=torch.float32, local_files_only=True).cuda()
    pipe = StableDiffusion3Pipeline.from_pretrained(m, transformer=net, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    reader = Reader35(pipe, vae, net); coords, _ = carrier()
    rows = prompts()['test'][:n]; q = []
    for start in range(0, n, 8):
        ids = list(range(start, min(start + 8, n)))
        with torch.no_grad():
            q.append(coords(reader.encode_image(load_images(folder, ids), [rows[i]['text'] for i in ids])).cpu())
        if start % 200 == 0:
            log(f'score {label}: {start + len(ids)}/{n}')
    q = torch.cat(q).double().numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, q=q, folder=str(folder))
    log(f'score {label}: xong')


def lpips(label, a, b, n=N_TEST):
    import torch
    import lpips as L
    out = RUNS / 'scores' / f'{label}_lpips.json'
    if out.exists():
        return
    net = L.LPIPS(net='alex', version='0.1').cuda().eval().requires_grad_(False); vals = []
    for start in range(0, n, 8):
        ids = list(range(start, min(start + 8, n)))
        with torch.no_grad():
            vals += net(load_images(a, ids, size=None), load_images(b, ids, size=None)).flatten().tolist()
    write(out, {'lpips': float(np.mean(vals)), 'n': n, 'a': str(a), 'b': str(b)})


# ---------------------------------------------------------------- metrics (score35.py, + exact32 / min bit / 2nd null)
def agg(q, key, size, repeats=100):
    """key_metrics convention: disjoint groups of `size` images (100 random partitions, seed 20261029 + size),
    mean coordinates per group, then decode. Returns bit acc, >=24/32 and exact-32 rates over groups."""
    n = len(q); g = n // size
    if g == 0:
        return None, None, None
    rng = np.random.default_rng(20261029 + size); ba, acc, ex = [], [], []
    for _ in range(repeats):
        ids = rng.permutation(n)[:g * size].reshape(g, size)
        correct = np.where(q[ids].mean(1) >= 0, 1, -1) == key
        ba.append(correct.mean()); acc.append((correct.sum(1) >= 24).mean()); ex.append(correct.all(1).mean())
    return float(np.mean(ba)), float(np.mean(acc)), float(np.mean(ex))


def agg32(q, key, seed=20261029 + 32, repeats=100):
    return agg(q, key, 32, repeats)[:2]


def metrics(wm, null, key, tau, null2=None):
    mw, mn = (np.where(wm >= 0, 1, -1) == key), (np.where(null >= 0, 1, -1) == key)
    sw, sn = (wm * key).mean(1), (null * key).mean(1)
    half, hit = np.arange(len(sw)) % 2, []
    for k in (0, 1):
        thr = np.quantile(sn[np.arange(len(sn)) % 2 != k], .99, method='higher')
        hit += list(sw[half == k] > thr)
    d = sw.mean() - sn.mean(); j = d / (sw.std() + sn.std())
    ba32, acc32 = agg32(wm, key); _, fpr32 = agg32(null, key)
    r = {'bit_acc': float(mw.mean()), 'accept24': float((mw.sum(1) >= 24).mean()), 'exact32': float((mw.sum(1) == 32).mean()),
         'min_bit_acc': float(mw.mean(0).min()), 'FPR24_null': float((mn.sum(1) >= 24).mean()),
         'score': float(sw.mean()), 'null_score': float(sn.mean()),
         'TPR_tau': float((sw >= tau).mean()), 'FPR_tau_null': float((sn >= tau).mean()),
         'TPR_null1': float(np.mean(hit)), 'n99': float((Z / j) ** 2) if j > 0 else None,
         'agg32_bit_acc': ba32, 'agg32_accept24': acc32, 'agg32_FPR24_null': fpr32, 'n': int(len(wm)), 'n_null': int(len(null))}
    for size in (8, 32):     # group aggregation: >=24/32 and exact 32 after averaging `size` student images
        b, a, e = agg(wm, key, size); _, fa, fe = agg(null, key, size)
        r.update({f'agg{size}_bit_acc': b, f'agg{size}_accept24': a, f'agg{size}_exact32': e,
                  f'agg{size}_FPR24_null': fa, f'agg{size}_exact32_null': fe})
    if null2 is not None:
        m2, s2 = (np.where(null2 >= 0, 1, -1) == key), (null2 * key).mean(1)
        r.update(FPR24_null_sd35=float((m2.sum(1) >= 24).mean()), FPR_tau_null_sd35=float((s2 >= tau).mean()))
    return r


def metrics_trustmark(wm, null, key, thr, null2=None):
    """TrustMark (100 raw bits, ECC off): bit acc, exact message, detection matches > thr (thr from 5000 clean SD3.5
    calibration images, 1% FPR), FPR on the null(s), TPR at 1% FPR of the null itself (two-fold cross-fit, strict >)."""
    mw, mn = (np.where(wm > 0, 1, -1) == key), (np.where(null > 0, 1, -1) == key)
    sw, sn = mw.sum(1), mn.sum(1); half, hit = np.arange(len(sw)) % 2, []
    for k in (0, 1):
        t = np.quantile(sn[np.arange(len(sn)) % 2 != k], .99, method='higher')
        hit += list(sw[half == k] > t)
    r = {'bit_acc': float(mw.mean()), 'exact100': float((sw == len(key)).mean()), 'min_bit_acc': float(mw.mean(0).min()),
         'mean_matches': float(sw.mean()), 'TPR_thr': float((sw > thr).mean()), 'FPR_thr_null': float((sn > thr).mean()),
         'null_bit_acc': float(mn.mean()), 'TPR_null1': float(np.mean(hit)), 'n': int(len(wm)), 'n_null': int(len(null))}
    g = len(wm) // 32
    if g:   # reference only (not native to TrustMark): mean logits of 32 images, then decode
        rng = np.random.default_rng(20261029 + 32); ba, ex = [], []
        for _ in range(100):
            ids = rng.permutation(len(wm))[:g * 32].reshape(g, 32)
            c = np.where(wm[ids].mean(1) > 0, 1, -1) == key; ba.append(c.mean()); ex.append(c.all(1).mean())
        r.update(agg32_bit_acc=float(np.mean(ba)), agg32_exact100=float(np.mean(ex)))
    if null2 is not None:
        m2 = (np.where(null2 > 0, 1, -1) == key).sum(1)
        r.update(FPR_thr_null_sd35=float((m2 > thr).mean()))
    return r


def coords(label):
    return np.load(RUNS / 'scores' / f'{label}.npz')['q']


if __name__ == '__main__':
    if sys.argv[1] == 'score':
        score(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1] == 'calibrate':
        calibrate_cm(Path(sys.argv[2]))
    elif sys.argv[1] == 'lpips':
        lpips(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        raise SystemExit(__doc__)
