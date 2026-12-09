# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform HTTP API and static frontend.

    uvicorn backend.app:app --port 8000

Every /api route except /api/health, /api/auth/login and the lab-agent routes needs a session (cookie or bearer).
Customer data (datasets, projects, jobs, board runs) is scoped to the caller's organisation."""

from __future__ import annotations

from .web import *  # noqa: F401,F403 - the app, startup and shared helpers
from .web import app  # noqa: F401

# the API domains, in the order their routes are registered (the original section order)
from .api.accounts import *  # noqa: E402,F401,F403
from .api.admin import *  # noqa: E402,F401,F403
from .api.system import *  # noqa: E402,F401,F403
from .api.pool import *  # noqa: E402,F401,F403
from .api.datasets import *  # noqa: E402,F401,F403
from .api.physics_aug import *  # noqa: E402,F401,F403
from .api.recordings_api import *  # noqa: E402,F401,F403
from .api.connectors_api import *  # noqa: E402,F401,F403
from .api.vpc_api import *  # noqa: E402,F401,F403
from .api.projects import *  # noqa: E402,F401,F403
from .api.jobs import *  # noqa: E402,F401,F403
from .api.automl import *  # noqa: E402,F401,F403
from .api.editor import *  # noqa: E402,F401,F403
from .api.multimodel_api import *  # noqa: E402,F401,F403
from .api.archlib_api import *  # noqa: E402,F401,F403
from .api.packages import *  # noqa: E402,F401,F403
from .api.security import *  # noqa: E402,F401,F403
from .api.enterprise import *  # noqa: E402,F401,F403
from .api.studio import *  # noqa: E402,F401,F403
from .api.farm import *  # noqa: E402,F401,F403
from .api.billing_api import *  # noqa: E402,F401,F403
from .api.health import *  # noqa: E402,F401,F403
from .api.onboarding import *  # noqa: E402,F401,F403
from .api.static import *  # noqa: E402,F401,F403

from . import httpsec as _httpsec  # noqa: E402
_httpsec.install(app)                # security headers + CSP, cross-site check, body limits (inside observability)
from . import observability as _observability  # noqa: E402
_observability.install(app)          # request ids, request metrics, access log (outermost of the app's middleware)
