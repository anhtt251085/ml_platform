# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Suite-wide settings. The request rate limits (backend/ratelimit.py) are off for the suite: every test signs in
from the same test-client address many times a minute. tests/test_round19_security.py switches them on for the
tests that exercise them (monkeypatch.setenv("SAI_PLATFORM_RATE_LIMITS", ...))."""

import os

os.environ.setdefault("SAI_PLATFORM_RATE_LIMITS", "0")
