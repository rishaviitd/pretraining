#!/bin/bash
# Machine + network check. Downloads nothing to disk.
set -e
cd "$(dirname "$0")/../.." && source .venv/bin/activate
echo "CPUs: $(nproc) | RAM free: $(free -g | awk "/Mem/{print \$7}") GB | Disk free: $(df -h . | awk "NR==2{print \$4}")"
python -c "import huggingface_hub as h, hf_xet; print(\"huggingface_hub\", h.__version__, \"| hf_xet ok\")"
python -c "from huggingface_hub import whoami; print(\"HF login:\", whoami()[\"name\"])" 2>/dev/null || echo "HF login: NOT logged in"
URL=https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet
echo "Speed test (500 MB to /dev/null):"
curl -sL -r 0-524287999 -o /dev/null -w "  %{speed_download}\n" $URL | awk "{printf \"  %.0f MB/s = %.2f Gbps\n\", \$1/1e6, \$1*8/1e9}"
