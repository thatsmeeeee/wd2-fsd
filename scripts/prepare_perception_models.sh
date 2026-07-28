#!/usr/bin/env zsh
set -euo pipefail

# Downloads exactly the agreed foundation-policy assets. They are cached under
# artifacts/ (ignored by Git), and this command neither starts training nor
# enables game control.
PYTHONPATH=src .venv/bin/python scripts/prepare_foundation_models.py "$@"
