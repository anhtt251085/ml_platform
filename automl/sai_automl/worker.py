# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Subprocess entry point of a trial: python -m sai_automl.worker <trial_spec.json>."""
import sys

from .trial import main

if __name__ == "__main__":
    main(sys.argv[1])
