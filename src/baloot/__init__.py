from importlib.metadata import version

__version__ = version("baloot")

from .parameters import parameter_count

from .device_management import acceleration_device

from .file_management import render_template
from .file_management import funnel

from .reproducibility import seed_python
from .reproducibility import seed_torch
from .reproducibility import seed_numpy
from .reproducibility import seed_everything, seed, set_seed

from .triangular import cot
from .triangular import arccot
from .triangular import coth
from .triangular import arccoth
from .triangular import haversin, haversine
from .triangular import hacoversin, hacoversine

from .reinforcement_learning import soft_update
from .reinforcement_learning import soft_update_all
from .reinforcement_learning import hard_update
from .reinforcement_learning import hard_update_all

from .tensors import shuffle
from .tensors import antidiagonal
from .tensors import trace
from .tensors import k_smallest
from .tensors import sinkhorn
from .tensors import k_largest

from .statistical import kurtosis
from .statistical import excess_kurtosis
from .statistical import statistical_moment
from .statistical import skewness

from .benchmark import benchmark_training


def __getattr__(name: str):
    if name == "pi":
        from .constants import pi

        return pi()
    elif name == "e":
        from .constants import e

        return e()
    elif name == "ln2":
        from .constants import ln2

        return ln2()
    elif name == "ln10":
        from .constants import ln10

        return ln10()
    elif name == "golden":
        from .constants import golden

        return golden()
    elif name == "sqrt2":
        from .constants import sqrt2

        return sqrt2()
    elif name == "sqrt3":
        from .constants import sqrt3

        return sqrt3()
    elif name == "sqrt5":
        from .constants import sqrt5

        return sqrt5()
    elif name in {"c", "light", "speed-light"}:
        from .constants import c

        return c()

    raise AttributeError(name=name)
