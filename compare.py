"""
Comparing two ways to solve a system of linear equations a*x = b:
  1. numpy.linalg.solve
  2. scipy.optimize.root

Run:  python compare.py
It runs the doctests, the random tests, and then draws the graph into comparison.png
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize


# ---------- part a ----------

def solve_with_root(a, b):
    """
    Solve the linear system a*x = b using scipy.optimize.root.
    The input is the same as numpy.linalg.solve:
      a - square matrix (n x n)
      b - vector of length n
    Returns the vector x.

    The idea: x solves a*x = b  <=>  x is a root of f(x) = a*x - b.
    The jacobian of f is just the matrix a, so we give it to root
    (otherwise root approximates it numerically and it is much slower).

    The example from the lecture (1.5*x1 + 4*x2 = 5050, x1 + x2 = 2200):
    >>> x = solve_with_root([[1, 1], [1.5, 4]], [2200, 5050])
    >>> np.allclose(x, [1500, 700])
    True

    >>> np.allclose(solve_with_root([[2]], [8]), [4])
    True

    >>> a = np.array([[3, 1], [1, 2]])
    >>> b = np.array([9, 8])
    >>> np.allclose(solve_with_root(a, b), np.linalg.solve(a, b))
    True

    Identity matrix - the solution is b itself:
    >>> np.allclose(solve_with_root(np.eye(3), [1, 2, 3]), [1, 2, 3])
    True

    >>> solve_with_root([[1, 2], [3, 4]], [1, 2, 3])
    Traceback (most recent call last):
    ...
    ValueError: a must be a square matrix and b must have the same length
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or b.shape != (a.shape[0],):
        raise ValueError("a must be a square matrix and b must have the same length")

    f = lambda x: a @ x - b
    jac = lambda x: a
    x0 = np.zeros(len(b))   # start guess
    result = optimize.root(f, x0, jac=jac)
    # sometimes root returns success=False with the message "not making good progress"
    # even though it already found the exact solution (it just can't improve it anymore).
    # so instead of trusting result.success, check that a*x is really close to b
    if not np.allclose(a @ result.x, b):
        raise ValueError("root did not find a solution: " + result.message)
    return result.x


# ---------- part b ----------

def random_system(n):
    """
    Returns a random matrix a (n x n) and a random vector b of length n.
    Adding n on the diagonal makes sure the matrix is not singular.
    """
    a = np.random.uniform(-10, 10, size=(n, n)) + n * np.eye(n)
    b = np.random.uniform(-100, 100, size=n)
    return a, b


def test_random_inputs(num_tests=100, max_size=50):
    """
    Runs solve_with_root on random inputs and compares to numpy.linalg.solve.
    Can be run with pytest too.
    """
    for _ in range(num_tests):
        n = np.random.randint(1, max_size + 1)
        a, b = random_system(n)
        expected = np.linalg.solve(a, b)
        actual = solve_with_root(a, b)
        assert np.allclose(actual, expected), f"wrong answer for n={n}"
        # also check that it really solves the equations
        assert np.allclose(a @ actual, b)


def test_random_integers():
    """ the same check but with integer matrices (like randint from the lecture) """
    for n in [1, 2, 5, 10, 30]:
        a = np.random.randint(-20, 20, size=(n, n)) + 50 * n * np.eye(n)
        b = np.random.randint(-100, 100, size=n)
        assert np.allclose(solve_with_root(a, b), np.linalg.solve(a, b))


# ---------- part c ----------

def average_time(solver, n, repeats):
    """ average running time (in seconds) of solver on random inputs of size n """
    total = 0
    for _ in range(repeats):
        a, b = random_system(n)
        start = time.perf_counter()
        solver(a, b)
        total += time.perf_counter() - start
    return total / repeats


def compare_performance(sizes=None, repeats=5, filename="comparison.png"):
    """
    Compares the running time of solve_with_root and numpy.linalg.solve
    on random inputs with sizes between 1 and 1000, and draws a graph
    of the average running time as a function of the input size.
    """
    if sizes is None:
        sizes = np.linspace(1, 1000, 21, dtype=int)

    numpy_times = []
    root_times = []
    for n in sizes:
        numpy_times.append(average_time(np.linalg.solve, n, repeats))
        root_times.append(average_time(solve_with_root, n, repeats))
        print(f"n={n}: numpy {numpy_times[-1]:.6f} sec, root {root_times[-1]:.6f} sec")

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(sizes, numpy_times, "o-", label="numpy.linalg.solve")
    plt.plot(sizes, root_times, "o-", label="scipy.optimize.root")
    plt.xlabel("input size (n)")
    plt.ylabel("average time (seconds)")
    plt.title("running time")
    plt.legend()
    plt.grid()

    # the numpy times are very small, so on a regular scale its line looks like 0.
    # with log scale on the y axis both lines can be seen
    plt.subplot(1, 2, 2)
    plt.plot(sizes, numpy_times, "o-", label="numpy.linalg.solve")
    plt.plot(sizes, root_times, "o-", label="scipy.optimize.root")
    plt.yscale("log")
    plt.xlabel("input size (n)")
    plt.ylabel("average time (seconds, log scale)")
    plt.title("running time - log scale")
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.savefig(filename)
    plt.show()


if __name__ == "__main__":
    import doctest
    print(doctest.testmod())

    test_random_inputs()
    test_random_integers()
    print("random tests passed")

    compare_performance()
