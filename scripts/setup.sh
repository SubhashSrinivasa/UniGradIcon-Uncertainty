#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p vendor
fetch_source() {
  local name="$1" url="$2" commit="$3"
  if [ ! -d "vendor/$name" ]; then
    git clone --filter=blob:none "$url" "vendor/$name"
    git -C "vendor/$name" checkout "$commit"
  fi
  if [ "$(git -C "vendor/$name" rev-parse HEAD)" != "$commit" ]; then
    echo "vendor/$name is at another commit; preserving it. Use a fresh workspace for this setup."
    exit 1
  fi
}
fetch_source ICON https://github.com/uncbiag/ICON.git 5987ff367d850cca7965c5b52e36524454c070fd
fetch_source uniGradICON https://github.com/uncbiag/uniGradICON.git 7678cebe3967ce506bfd2c92489b324c349cb1cc
if [ ! -d .venv ]; then
  uv venv --python 3.11 .venv
fi
uv pip install --python .venv/bin/python -r requirements.lock
uv pip install --python .venv/bin/python --no-deps -e vendor/ICON -e vendor/uniGradICON -e .
