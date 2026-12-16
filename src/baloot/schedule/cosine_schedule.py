import math

def cosine_schedule(a: float, b: float, total_steps: int, t: int):
    return b + (a - b) * (1 + math.cos(math.pi * t / total_steps)) / 2
