import time
import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize


# part a

def solve_with_root(a, b):
    """
    Solves the equation a*x = b using scipy.optimize.root.
    a is a square matrix and b is a vector, like the input of numpy.linalg.solve.
    x is a solution of a*x = b exactly when x is a root of f(x) = a*x - b.

    The example from the lecture:
    >>> x = solve_with_root([[1, 1], [1.5, 4]], [2200, 5050])
    >>> np.allclose(x, [1500, 700])
    True

    >>> np.allclose(solve_with_root([[2]], [8]), [4])
    True

    >>> np.allclose(solve_with_root(np.eye(3), [1, 2, 3]), [1, 2, 3])
    True
    """
    a = np.array(a)
    b = np.array(b)
    f = lambda x: a @ x - b
    x0 = np.zeros(len(b))
    result = optimize.root(f, x0)
    return result.x


# part b

def check_random_inputs(num_tests=100):
    """
    Runs solve_with_root on random inputs and compares the result to numpy.linalg.solve.
    """
    passed = 0
    for i in range(num_tests):
        n = np.random.randint(1, 50)
        a = np.random.random(size=(n, n))
        b = np.random.random(size=n)
        if np.allclose(solve_with_root(a, b), np.linalg.solve(a, b)):
            passed += 1
        else:
            print("wrong answer for n =", n)
    print(f"{passed} out of {num_tests} random tests passed")


# part c

def compare_performance(repeats=10):
    """
    Compares the running time of solve_with_root and numpy.linalg.solve
    on random inputs of sizes between 1 and 1000,
    and draws a graph of the average running time for each function.
    """
    sizes = np.linspace(1, 1000, 21, dtype=int)
    numpy_times = []
    root_times = []
    for n in sizes:
        numpy_total = 0
        root_total = 0
        for i in range(repeats):
            a = np.random.random(size=(n, n))
            b = np.random.random(size=n)

            start = time.time()
            np.linalg.solve(a, b)
            numpy_total += time.time() - start

            start = time.time()
            solve_with_root(a, b)
            root_total += time.time() - start
        numpy_times.append(numpy_total / repeats)
        root_times.append(root_total / repeats)

    plt.subplot(1, 2, 1)
    plt.plot(sizes, numpy_times)
    plt.xlabel("input size")
    plt.ylabel("average time (seconds)")
    plt.title("numpy.linalg.solve")
    plt.grid()

    plt.subplot(1, 2, 2)
    plt.plot(sizes, root_times)
    plt.xlabel("input size")
    plt.title("scipy.optimize.root")
    plt.grid()

    plt.savefig("comparison.png")
    plt.show()


if __name__ == "__main__":
    import doctest
    print(doctest.testmod())
    check_random_inputs()
    compare_performance()
