def linear_schedule(a: float, b: float, total_steps: int, t: int):
    return a + (b - a) * t / total_steps
