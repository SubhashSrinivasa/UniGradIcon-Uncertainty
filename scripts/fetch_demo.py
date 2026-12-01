"""Download just the official ICON test pair and uniGradICON release weights.

No dataset-wide sync. Known test-image SHA512 hashes are from Kitware file API.
"""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    ("data/2_T1w_acpc_dc_restore_brain.nii.gz",
     "https://data.kitware.com/api/v1/file/638539f211dab8142820d0ed/download",
     "badd71cc3d6126fea4f98ad559838bd13263e3c620455224a9b6618ef6910e40b96d2991456cacd4933f2f8bc8b5c0a36efd76a91a272157579a200e4ba3b5e9"),
    ("data/8_T1w_acpc_dc_restore_brain.nii.gz",
     "https://data.kitware.com/api/v1/file/638539ed11dab8142820d0ea/download",
     "2b21d46fef5ceb35b49063740a525b8cfa0b2d113dd49135c99fcdc3310bb9d42162f9aaa8d31d09b507fd2456a90022210391bdcccc477cf7d901c3731f9f0d"),
    ("network_weights/unigradicon1.0/Step_2_final.trch",
     "https://github.com/uncbiag/uniGradICON/releases/download/unigradicon_weights/Step_2_final.trch", None),
]


def main():
    manifest = []
    for relative,url,expected in FILES:
        path = ROOT/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            print(f"Downloading {relative}",flush=True)
            partial = path.with_suffix(path.suffix+".partial")
            urllib.request.urlretrieve(url,partial)
            partial.rename(path)
        with path.open("rb") as f:
            digest = hashlib.file_digest(f,"sha512").hexdigest()
        if expected and digest != expected:
            raise RuntimeError(f"SHA512 mismatch: {path}")
        manifest.append({"path":relative,"url":url,"sha512":digest,"bytes":path.stat().st_size,
                         "hash_verified_against_kitware":expected is not None})
    (ROOT/"data/manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Demo assets ready; hashes recorded in data/manifest.json")


if __name__ == "__main__":
    main()
