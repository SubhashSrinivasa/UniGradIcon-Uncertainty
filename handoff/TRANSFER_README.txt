REMOTE TRANSFER INSTRUCTIONS

After cloning the same source commit on the GPU server, copy results/remote_handoff.tar.gz from this Mac. Extract it inside the cloned repository so data/, results/, and handoff/ land at the repository root. Extract into a fresh clone; preserve any existing server experiments.

Example from the Mac (replace USER, SERVER and remote repository path):

scp results/remote_handoff.tar.gz USER@SERVER:/tmp/

Then on the server:

cd /path/to/cloned/unigradiconvari
tar -xzf /tmp/remote_handoff.tar.gz
python3 - <<'PY'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('handoff/TRANSFER_MANIFEST.json').read_text())
for item in manifest['files']:
    p = Path(item['path'])
    with p.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    assert h.hexdigest() == item['sha256'], f'Hash mismatch: {p}'
print('Verified', len(manifest['files']), 'transferred files')
print('Expected source Git commit:', manifest['source_git_commit'])
PY

Give handoff/REMOTE_AGENT_PROMPT.txt to the coding agent after extraction. It contains both the server handoff and the complete original follow-up request. No local Codex attachment paths are needed on the server.

INCLUDED

- data/: the two original real MRI scans and original asset manifest.
- results/brain_train/base.npz: ONE canonical real base, containing preprocessed moving/fixed images, final phi0 and deterministic warp.
- results/brain_train/head.pt and predicted_scale.npz: original real head and scale field.
- results/synthetic_train/head.pt and predicted_scale.npz: original synthetic head and scale field.
- Historical result JSON/CSV, PNG figures, logs and text checks across the original runs.
- This handoff prompt, transfer instructions and per-file SHA256 manifest.

NOT INCLUDED

- .venv/, vendor/, caches, or a pretrained model checkpoint. Recreate the environment and fetch the official checkpoint on the server. Source/configs/tests are supplied by Git.
- Large sampled-volume and moments NPZ files, synthetic base NPZ files, and duplicate real base NPZ files. These are not required to conduct fresh paired diagnostics with the canonical real base. Historical commands that reference omitted caches must be adjusted explicitly, not treated as ready-to-run new investigations.

No transfer of all 1.4 GB of old results is necessary. The selected bundle preserves the existing mean map, learned heads, measured summaries and figures needed for this handoff.
