"""Add sampler fields to the base experiment configs and derive DDIM variants."""
import os

BASES = [
    'mvp_chair_full',
    'mvp_chair_no_mdm',
    'mvp_chair_no_jmtp',
    'mvp_chair_pure',
    'pcn_chair_full',
]

DDPM_BLOCK = (
    "  sampler: ddpm           # ddpm | ddim (sampling only; training is unchanged)\n"
    "  ddim_steps: 100         # number of reverse steps when sampler is ddim\n"
    "  ddim_eta: 0.0           # 0.0 = deterministic DDIM, 1.0 = DDPM-like stochasticity\n"
)

DDIM_BLOCK = (
    "  sampler: ddim           # ddpm | ddim (sampling only; training is unchanged)\n"
    "  ddim_steps: 100         # number of reverse steps when sampler is ddim\n"
    "  ddim_eta: 0.0           # 0.0 = deterministic DDIM, 1.0 = DDPM-like stochasticity\n"
)

ANCHOR = "  model_var_type: fixedsmall\n"

for base in BASES:
    path = os.path.join('configs', base + '.yaml')
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()

    assert ANCHOR in text, f'anchor not found in {path}'

    # Drop any pre-existing ddim block, leaving at most the ddpm block after the anchor.
    text = text.replace(DDIM_BLOCK, '')

    if text.count('sampler:') == 0:
        ddpm_text = text.replace(ANCHOR, ANCHOR + DDPM_BLOCK, 1)
        with open(path, 'w', encoding='utf-8', newline='') as f:
            f.write(ddpm_text)
    elif 'sampler: ddpm' in text:
        ddpm_text = text
    else:
        print(f'skip (unexpected sampler state): {path}')
        continue

    # Derive the ddim variant by swapping the ddpm block for the ddim block.
    ddim_text = ddpm_text.replace(DDPM_BLOCK, DDIM_BLOCK, 1)
    assert ddim_text != ddpm_text, f'failed to derive ddim variant for {path}'
    # Mark the header line as the DDIM sampler variant.
    lines = ddim_text.splitlines(keepends=True)
    lines[0] = lines[0].rstrip('\n') + ' DDIM sampler variant.\n'
    ddim_path = os.path.join('configs', base + '_ddim.yaml')
    with open(ddim_path, 'w', encoding='utf-8', newline='') as f:
        f.write(''.join(lines))
    print(f'wrote {path} (patched) and {ddim_path}')
