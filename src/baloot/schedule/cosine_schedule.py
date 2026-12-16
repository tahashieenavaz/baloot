import math
from baloot.helpers import clamp

def cosine_schedule(a: float, b: float, total_steps: int, t: int):
    return clamp(b + (a - b) * (1 + math.cos(math.pi * t / total_steps)) / 2, minimum=min(a, b), maximum=max(a, b)) 
