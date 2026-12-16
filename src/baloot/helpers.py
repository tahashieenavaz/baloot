from numbers import Number

def clamp(target: Number, minimum: Number, maximum: Number):
    if target > maximum:
        return maximum
    
    if target < minimum:
        return minimum

    return target
