import math

def sine_schedule(a: float, b: float, total_steps: int, t: int):
    return a + (b - a) * math.sin(math.pi * t / (2 * total_steps))
