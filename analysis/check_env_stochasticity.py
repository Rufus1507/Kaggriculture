import sys
from pathlib import Path
_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from kaggle_environments import make
import kaggle_environments.envs.kaggriculture.kaggriculture as k_env

# Let's inspect k_env functions
print("k_env attributes:", [x for x in dir(k_env) if not x.startswith("__")])

# Check if environment uses random numbers during the game:
import inspect
print("\nk_env source of interpreter:")
try:
    print(inspect.getsource(k_env.interpreter)[:1000])
except Exception as e:
    print("Error:", e)
