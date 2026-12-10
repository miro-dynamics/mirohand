"""Load the geometry runtime and pinned dependencies from a release checkout."""

import hashlib
from pathlib import Path
import sys


DEFAULT_BUNDLE = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def bootstrap(bundle):
    """Resolve dependencies from the selected release bundle."""
    bundle = Path(bundle).resolve()
    modules = ('manopth', 'mano')
    roots = [bundle]
    for name in modules:
        module = sys.modules.get(name)
        if module is not None and getattr(module, '__file__', None):
            allowed = (bundle, (bundle / '_deps/manopth').resolve())
            if not any(Path(module.__file__).resolve().is_relative_to(path) for path in allowed):
                raise RuntimeError(f'{name} was imported from another checkout; use a fresh process')
    for dep in ('manopth', 'VideoX-Fun', 'ACE-Ego-Hand'):
        path = bundle / '_deps' / dep
        if path.exists():
            roots.append(path)
    for path in reversed(list(map(str, roots))):
        if path not in sys.path:
            sys.path.insert(0, path)
    from .geometry.mano_compat import enable_legacy_mano_loading
    enable_legacy_mano_loading()
    return bundle
