#!/bin/bash
# Print the axiom dependencies of the formalized SparTheorems results.
# Runs inside the built lake project (default $HOME/SparTheorems; override
# with SPAR_PROJECT=...). The probe file is temporary and removed afterward.
set -eu
export PATH="$HOME/.elan/bin:$PATH"

PROJECT="${SPAR_PROJECT:-$HOME/SparTheorems}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

cat > "$TMP_DIR/print_axioms.lean" <<'EOF'
import SparTheorems.TestAx
EOF

cd "$PROJECT"
lake env lean "$TMP_DIR/print_axioms.lean"
