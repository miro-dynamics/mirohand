"""Load the Wan modules of the pinned VideoX-Fun checkout."""
import importlib
from importlib.util import find_spec
from pathlib import Path
import sys
from types import ModuleType


def load_wan_components():
    # Skip the eager multimodel registry. Its audio and unrelated video dependencies
    # are unnecessary for the three Wan components used here.
    videox = Path(next(path for path in find_spec('videox_fun').submodule_search_locations))
    for name in ('models', 'dist', 'utils'):
        qualified = 'videox_fun.'+name
        if qualified not in sys.modules:
            package = ModuleType(qualified)
            package.__path__ = [str(videox/name)]
            sys.modules[qualified] = package

    dist = sys.modules['videox_fun.dist']
    fuser = importlib.import_module('videox_fun.dist.fuser')
    for name in ('get_sequence_parallel_rank', 'get_sequence_parallel_world_size',
                 'get_sp_group', 'xFuserLongContextAttention'):
        setattr(dist, name, getattr(fuser, name))
    dist.usp_attn_forward = importlib.import_module('videox_fun.dist.wan_xfuser').usp_attn_forward
    sys.modules['videox_fun.utils'].cfg_skip = importlib.import_module('videox_fun.utils.cfg_optimization').cfg_skip


load_wan_components()
