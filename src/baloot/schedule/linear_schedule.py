from baloot.helpers import clamp

def linear_schedule(a: float, b: float, total_steps: int, t: int):
    return clamp(a + (b - a) * t / total_steps, maximum=max(a, b), minimum=min(a, b))
