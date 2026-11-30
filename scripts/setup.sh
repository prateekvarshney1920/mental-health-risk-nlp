#!/usr/bin/env bash
# One-command setup for macOS / Linux. Windows: follow README §11 (PowerShell).
#
#   scripts/setup.sh                       # environment + tests; app runs on the saved SVM
#   scripts/setup.sh --with-bert           # also the optional BERT extra (torch, transformers)
#   scripts/setup.sh --accept-license      # also download the dataset and rebuild the splits
#   scripts/setup.sh --venv ~/.venvs/mhrnlp   # put the environment elsewhere
#
# --accept-license is never assumed: it records that YOU accept the dataset's licence
# terms (docs/DATASET_SELECTION.md §15). Without the data, data-dependent tests skip and
# the dashboard and API still run from the committed model and evidence files.
#
# The BERT checkpoint (~440 MB) is not downloaded by this script; see models/README.md.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${MHRNLP_VENV:-$ROOT/.venv}"
WITH_BERT=0
ACCEPT_LICENSE=0
RUN_TESTS=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-bert) WITH_BERT=1 ;;
    --accept-license) ACCEPT_LICENSE=1 ;;
    --skip-tests) RUN_TESTS=0 ;;
    --venv) VENV="$2"; shift ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

say() { printf '\n==> %s\n' "$*"; }

# ---- Python 3.12 ----------------------------------------------------------
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  for c in python3.12 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
      PY="$c"; break
    fi
  done
fi
if [[ -z "$PY" ]]; then
  echo "Python 3.12 is required (the saved model needs scikit-learn 1.9.1 on Python 3.12)." >&2
  echo "Install it, or point PYTHON=/path/to/python3.12 at it." >&2
  exit 1
fi

# ---- Environment ----------------------------------------------------------
case "$VENV" in
  *"Mobile Documents"*|*OneDrive*)
    echo "Warning: $VENV is in a cloud-synced folder; use --venv to place it elsewhere." >&2 ;;
esac
if [[ ! -x "$VENV/bin/python" ]]; then
  say "Creating virtual environment at $VENV"
  "$PY" -m venv "$VENV"
fi
VPY="$VENV/bin/python"
"$VPY" -m pip install --quiet --upgrade pip

say "Installing requirements.txt"
REQS=(-r "$ROOT/requirements.txt")
if [[ $WITH_BERT -eq 1 ]]; then
  say "Including the optional BERT extra (torch, transformers; about 1 GB)"
  REQS+=(-r "$ROOT/requirements-bert-extra.txt")
fi
"$VPY" -m pip install --quiet "${REQS[@]}"

# ---- Data (only with explicit licence acceptance) --------------------------
cd "$ROOT"
if [[ $ACCEPT_LICENSE -eq 1 ]]; then
  say "Downloading the dataset (licence accepted on the command line)"
  "$VPY" src/download_dataset.py --accept-license
  say "Cleaning and splitting (checks the recorded split fingerprints)"
  "$VPY" src/preprocess.py
elif [[ ! -f data/processed/test.csv ]]; then
  echo "Dataset not present. Data-dependent tests will skip. To fetch it, re-run with --accept-license."
fi

# ---- BERT checkpoint status -----------------------------------------------
if [[ $WITH_BERT -eq 1 ]]; then
  "$VPY" - <<'EOF'
from src.bert_service import missing_requirements
m = missing_requirements()
print("BERT ready." if not m else "BERT not offered yet: missing " + ", ".join(m) +
      ". See models/README.md, 'Optional BERT checkpoint'.")
EOF
fi

# ---- Tests -----------------------------------------------------------------
if [[ $RUN_TESTS -eq 1 ]]; then
  say "Running tests"
  "$VPY" -m pytest tests/ -q
fi

say "Done. Next:"
cat <<EOF
  source "$VENV/bin/activate"
  streamlit run app/streamlit_app.py                     # dashboard, http://localhost:8501
  uvicorn src.api:app --host 127.0.0.1 --port 8000       # API, docs at /docs
  MHRNLP_API_URL=http://127.0.0.1:8000 streamlit run app/streamlit_app.py   # dashboard on the API
EOF
