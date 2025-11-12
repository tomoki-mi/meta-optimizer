import math

def branin(x1: float, x2: float) -> float:
    """
    Computes the Branin function, a common benchmark for optimization.
    The function has two input variables, x1 and x2.
    """
    a = 1.0
    b = 5.1 / (4.0 * math.pi**2)
    c = 5.0 / math.pi
    r = 6.0
    s = 10.0
    t = 1.0 / (8.0 * math.pi)

    term1 = a * (x2 - b * x1**2 + c * x1 - r)**2
    term2 = s * (1 - t) * math.cos(x1)

    return term1 + term2 + s

# Metadata for the function
METADATA = {
    "name": "Branin Function",
    "description": "A standard benchmark function for optimization with two input variables.",
    "parameters": [
        {
            "name": "x1",
            "label": "X1",
            "type": "float",
            "min": -5.0,
            "max": 10.0,
        },
        {
            "name": "x2",
            "label": "X2",
            "type": "float",
            "min": 0.0,
            "max": 15.0,
        },
    ],
}
