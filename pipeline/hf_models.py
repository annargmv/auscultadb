"""Hugging Face models used by the project — one registry, one access check, one memory-aware loader.

Every script that uses a model from the Hugging Face Hub loads it through here, so access problems, licences and memory
limits are handled the same way everywhere.

  python3 pipeline/hf_models.py                      # access, licence and size of every registered model
  python3 pipeline/hf_models.py --download KEY       # fetch the weights into the Hugging Face cache

Access: the token is the environment's Hugging Face network secret (code sends the placeholder `proxy-injected`; the proxy
replaces it). Gated models need their terms accepted once, on the model's page, by the account that owns the token — the
check below says which ones still need that.

Memory: the cloud machine has ~15 GB of RAM and Gemma 4 / MedGemma 2 E4B ship 16 GB of bf16 weights. transformers 5 loads
safetensors memory-mapped, so a plain load starts in seconds and reads weights from disk as they are used; 5.25 GB of that is a
per-layer lookup table (embed_tokens_per_layer) of which each word touches a few rows. Measured: 10.4 GB resident, transcription
~5 s and a 100-token answer ~27 s on 4 CPUs. accelerate disk offload (load(..., offload=True)) reloads offloaded tensors on
every forward pass — fine for one pass per recording, ~20× slower for generation — so it is only used when asked for.
Nothing here changes a model's weights or outputs; it only changes where they are held.
"""
import os, sys, json, math, urllib.request, urllib.error
from paths import ROOT

REGISTRY = {
    'hear': {'repo': 'google/hear-pytorch', 'kind': 'audio embedding (2-s windows, 16 kHz)', 'licence': 'HAI-DEF terms of use',
             'used_by': 'hear_embed.py → hear_probe.py (Discoveries 9, research only)'},
    'medgemma1_4b': {'repo': 'google/medgemma-4b-it', 'kind': 'image + text model', 'licence': 'HAI-DEF terms of use',
                     'used_by': 'medgemma_draft.py (research; the pages use the fixed-template summary)'},
    'gemma4_e4b': {'repo': 'google/gemma-4-E4B-it', 'kind': 'audio + image + text model (base of MedGemma 2 4B)', 'licence': 'Apache-2.0',
                   'used_by': 'audio_llm_probe.py (comparator: same architecture, no medical training)'},
    'medgemma2_e4b': {'repo': 'google/medgemma-2-E4B-it', 'kind': 'audio + image + text model (medical speech; 16 kHz, ≤ 30 s)',
                      'licence': 'HAI-DEF terms of use', 'used_by': 'audio_llm_probe.py'},
}
API = 'https://huggingface.co'


def token():
    return os.environ.get('HF_TOKEN', 'proxy-injected')


def _get(url, head=False):
    req = urllib.request.Request(url, method='HEAD' if head else 'GET', headers={'Authorization': f'Bearer {token()}'})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, (None if head else r.read())
    except urllib.error.HTTPError as e:
        return e.code, None


def access(key):
    """Can this session download the model? → {'status': 'ok' | 'terms not accepted' | 'not found' | 'error <code>', ...}"""
    m = REGISTRY[key]; repo = m['repo']
    code, body = _get(f'{API}/api/models/{repo}?expand%5B%5D=gated&expand%5B%5D=safetensors&expand%5B%5D=cardData')
    if code != 200: return {**m, 'key': key, 'status': 'not found' if code == 404 else f'error {code}'}
    info = json.loads(body); params = (info.get('safetensors') or {}).get('total')
    probe, _ = _get(f'{API}/{repo}/resolve/main/config.json', head=True)
    status = 'ok' if probe in (200, 302, 307) else 'terms not accepted' if probe in (401, 403) else f'error {probe}'
    return {**m, 'key': key, 'status': status, 'gated': info.get('gated'), 'params': params,
            'licenceOnHub': (info.get('cardData') or {}).get('license'), 'page': f'{API}/{repo}'}


def _avail_ram():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'): return int(line.split()[1]) * 1024
    return 8 * 2**30


def load(key, dtype='bfloat16', threads=None, offload=False):
    """(processor, model) for a registered model, in eval mode; memory-mapped weights, or accelerate disk offload if asked."""
    import torch, transformers
    from transformers import AutoProcessor, AutoConfig
    a = access(key)
    if a['status'] != 'ok':
        raise SystemExit(f"{a['repo']}: {a['status']}. " + (f"Accept the terms at {a['page']} with the account that owns the token." if a['status'] == 'terms not accepted' else ''))
    torch.set_num_threads(threads or os.cpu_count() or 4)
    repo = a['repo']; cfg = AutoConfig.from_pretrained(repo, token=token())
    cls = getattr(transformers, (cfg.architectures or ['AutoModel'])[0])
    dt = getattr(torch, dtype); need = (a.get('params') or 0) * torch.tensor([], dtype=dt).element_size(); avail = _avail_ram()
    kw = {'token': token(), 'dtype': dt}
    if offload and need and need > 0.7 * avail:
        off = ROOT / 'build' / 'hf_offload' / key; off.mkdir(parents=True, exist_ok=True)
        kw.update(device_map='auto', max_memory={'cpu': f'{max(1, math.floor(0.55 * avail / 2**30))}GiB'}, offload_folder=str(off))
        print(f'{repo}: weights {need / 2**30:.1f} GiB > 70 % of free RAM ({avail / 2**30:.1f} GiB) → part kept on disk ({off})', flush=True)
    proc = AutoProcessor.from_pretrained(repo, token=token())
    model = cls.from_pretrained(repo, **kw).eval()
    return proc, model


def main():
    if '--download' in sys.argv:
        from huggingface_hub import snapshot_download
        key = sys.argv[sys.argv.index('--download') + 1]; a = access(key)
        if a['status'] != 'ok': raise SystemExit(f"{a['repo']}: {a['status']} — {a['page']}")
        print(snapshot_download(a['repo'], token=token())); return
    print(f"{'key':15s} {'status':20s} {'params':>8s}  licence / used by")
    for k in REGISTRY:
        a = access(k); p = a.get('params')
        print(f"{k:15s} {a['status']:20s} {(f'{p / 1e9:.1f} B' if p else '—'):>8s}  {a['licence']} · {a['used_by']}")
        if a['status'] == 'terms not accepted': print(f"{'':15s} → accept the terms at {a['page']} (signed in as the token's account)")


if __name__ == '__main__':
    main()
