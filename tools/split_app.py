# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""One-off refactor: split backend/app.py by its section headers into backend/api/<domain>.py, with no behaviour
change. backend/web.py keeps the FastAPI app, startup and the helpers several domains share; backend/app.py
imports the domain modules in the original section order (route registration order is unchanged) and re-exports
their public names. Kept in the repository as the record of how the split was made."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "backend" / "app.py"
MODULES = ["accounts", "admin", "system", "pool", "datasets", "physics_aug", "recordings_api", "connectors_api",
           "vpc_api", "projects", "jobs", "automl", "editor", "multimodel_api", "archlib_api", "packages", "studio",
           "farm", "static"]


def names_used(node) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | \
        {n.value.id for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}


def defined(node) -> list:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def main():
    src = SRC.read_text()
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    heads = [i for i, ln in enumerate(lines) if re.match(r"^# ---- ", ln)]
    assert len(heads) == len(MODULES), (len(heads), len(MODULES))
    bounds = [(0, heads[0])] + [(heads[k], heads[k + 1] if k + 1 < len(heads) else len(lines))
                                for k in range(len(heads))]

    def sec(lineno):                                   # 1-based line -> section index
        return next(k for k, (a, b) in enumerate(bounds) if a < lineno <= b)

    nodes = [n for n in tree.body]
    import_nodes = [n for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom)) and sec(n.lineno) == 0]
    imported = {}
    for n in import_nodes:
        for a in n.names:
            imported[(a.asname or a.name).split(".")[0]] = n
    owner = {}
    for n in nodes:
        for name in defined(n):
            owner[name] = sec(n.lineno)
    # helpers a section uses from a LATER section move to web.py (with what they need from their own section)
    move = set()
    for n in nodes:
        k = sec(n.lineno)
        for name in names_used(n):
            if name in owner and owner[name] > k and owner[name] != 0:
                move.add(name)
    changed = True
    while changed:
        changed = False
        for n in nodes:
            if any(d in move for d in defined(n)):
                for name in names_used(n):
                    if name in owner and owner[name] != 0 and name not in move:
                        move.add(name)
                        changed = True

    def seg(n):                                        # source of a top-level node, decorators and comments above
        start = (n.decorator_list[0].lineno if getattr(n, "decorator_list", None) else n.lineno) - 1
        while start > 0 and lines[start - 1].lstrip().startswith("#") and not re.match(r"^# ---- ", lines[start - 1]):
            start -= 1
        return start, n.end_lineno

    moved_nodes = [n for n in nodes if any(d in move for d in defined(n))]
    moved_spans = [seg(n) for n in moved_nodes]

    def text_of(a, b):
        return "".join(ln for i, ln in enumerate(lines[a:b], start=a)
                       if not any(s <= i < e for s, e in moved_spans))

    def import_block(used: set) -> str:
        out, seen = [], set()
        for n in import_nodes:
            if isinstance(n, ast.ImportFrom):
                keep = [a for a in n.names if (a.asname or a.name) in used]
                if not keep:
                    continue
                mod = "." * n.level + (n.module or "")
                if n.level and n.module is None:
                    mod = "." * (n.level + 1)
                elif n.level:
                    mod = "." * (n.level + 1) + n.module
                names = ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in keep)
                line = f"from {mod} import {names}"
            else:
                keep = [a for a in n.names if (a.asname or a.name).split(".")[0] in used]
                if not keep:
                    continue
                line = "import " + ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in keep)
            if line not in seen:
                seen.add(line)
                out.append(line)
        return "\n".join(out)

    header_end = bounds[0][1]
    header_body = "".join(lines[:header_end])
    doc = ast.get_docstring(tree)
    # ---- web.py: the header (app, startup, shared helpers) + the moved helpers, in their original order
    web = header_body.replace(f'"""{doc}"""', '"""SAI Platform web core: the FastAPI app, startup, and the helpers several '
                              'API domains share (backend/api/*).\n\n' + doc + '"""')
    web = web.replace("from . import (", "from . import (", 1)
    moved_src = "".join("".join(lines[a:b]) + "\n" for a, b in sorted(moved_spans))
    (ROOT / "backend" / "web.py").write_text(web.rstrip() + "\n\n\n# ---- shared by several API domains " + "-" * 74
                                             + "\n" + moved_src.rstrip() + "\n")
    web_names = {nm for n in ast.parse((ROOT / "backend" / "web.py").read_text()).body for nm in defined(n)}
    # ---- api/<domain>.py
    api = ROOT / "backend" / "api"
    api.mkdir(exist_ok=True)
    (api / "__init__.py").write_text('"""The platform HTTP API, one module per domain (registered in this order by '
                                     'backend/app.py)."""\n')
    exports = []
    for k, mod in enumerate(MODULES, start=1):
        a, b = bounds[k]
        body = text_of(a, b)
        # lazy relative imports inside the moved code meant `backend`; one package deeper they need ".."
        body = re.sub(r"(^\s*)from \.(\w*) import", lambda m: f"{m.group(1)}from ..{m.group(2)} import", body,
                      flags=re.M)
        btree = ast.parse(body)
        used = names_used(btree)
        own = {nm for n in btree.body for nm in defined(n)}
        from_web = sorted(nm for nm in used if nm in web_names and nm not in own)
        from_mods = {}
        for nm in sorted(used - own):
            o = owner.get(nm)
            if o and nm not in web_names and nm not in move:
                assert o < k, (mod, nm, o)
                from_mods.setdefault(MODULES[o - 1], []).append(nm)
        head = [f"# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.",
                f'"""SAI Platform API: {lines[a].strip()[7:].rstrip("- ").strip()}."""', "",
                "from __future__ import annotations", "", import_block(used)]
        if from_web:
            head.append(f"from ..web import {', '.join(from_web)}")
        for m, nms in from_mods.items():
            head.append(f"from .{m} import {', '.join(nms)}")
        text = "\n".join(h for h in head if h is not None) + "\n\n" + body.lstrip("\n")
        (api / f"{mod}.py").write_text(text.rstrip() + "\n")
        exports.append(mod)
    # ---- app.py: the entry point
    app_py = [f'"""{doc}"""', "", "from __future__ import annotations", "",
              "from .web import *  # noqa: F401,F403 - the app, startup and shared helpers",
              "from .web import app  # noqa: F401", "",
              "# the API domains, in the order their routes are registered (the original section order)"]
    for m in exports:
        app_py.append(f"from .api.{m} import *  # noqa: E402,F401,F403")
    (ROOT / "backend" / "app.py").write_text(
        "# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.\n"
        + "\n".join(app_py) + "\n")
    print("moved to web.py:", sorted(move))


if __name__ == "__main__":
    sys.exit(main())
