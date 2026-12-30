# Source this file from the repository root to set PYTHONPATH for the current shell.
python -m pip install -e '.[imagenet256]' || return 1

if [ ! -e third_party/LightningDiT/.git ]; then
    git clone https://github.com/hustvl/LightningDiT.git third_party/LightningDiT || return 1
fi
git -C third_party/LightningDiT checkout --detach f315f25b6aaad600b4d8e50a8167ce06f2e957f3 || return 1

if [[ ":${PYTHONPATH:-}:" != *":$PWD/third_party/LightningDiT:"* ]]; then
    export PYTHONPATH="$PWD/third_party/LightningDiT${PYTHONPATH:+:$PYTHONPATH}"
fi
