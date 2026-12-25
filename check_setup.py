#!/usr/bin/env python3
"""
check that your computer is ready for the ChAMELEON summer school

run this script from the top folder of the repository:

    python check_setup.py

the script checks your python version and the required packages, runs a
few small computations, and downloads the MNIST data set into the folder
data/ (so that you do not depend on the wifi during the summer school).
at the end, it prints a summary; if anything fails, please email this
summary to the organizer (see SETUP.md).

options:
    --skip-download   do not download the MNIST data set
"""

import os
import platform
import sys
import tempfile
import traceback

# data is stored in data/ next to this script; the hands-on scripts expect
# it there when they are run from the top folder of the repository
DATADIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

results = []   # list of (name, status, message); status in PASS, WARN, FAIL
versions = {}  # package name -> version string


def run_check(name, fun):
    """run a single check and record the result; never raises"""
    print(f"checking {name} ...", flush=True)
    try:
        status, msg = fun()
    except Exception as e:
        status = "FAIL"
        msg = f"{type(e).__name__}: {e}"
        if os.environ.get("CHECK_SETUP_DEBUG"):
            traceback.print_exc()
    results.append((name, status, msg))


def check_python():
    v = sys.version_info
    versions["python"] = platform.python_version()
    if v < (3, 9):
        return "FAIL", f"python {versions['python']} is too old; install python 3.12"
    if v < (3, 10):
        return "WARN", f"python {versions['python']} works for now, but python 3.12 is recommended"
    return "PASS", f"python {versions['python']}"


def check_numpy():
    import numpy as np
    versions["numpy"] = np.__version__
    rng = np.random.default_rng(0)
    a = rng.standard_normal((200, 100))
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    err = np.linalg.norm(a - (u * s) @ vt) / np.linalg.norm(a)
    if err > 1e-10:
        return "FAIL", f"SVD reconstruction error too large ({err:.1e})"
    return "PASS", f"numpy {np.__version__} (SVD ok)"


def check_scipy():
    import numpy as np
    import scipy
    import scipy.sparse as sps
    import scipy.sparse.linalg as spla
    versions["scipy"] = scipy.__version__
    # 1D poisson problem with dirichlet boundary conditions
    n = 500
    lap = sps.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csc")
    b = np.ones(n)
    x = spla.spsolve(lap, b)
    res = np.linalg.norm(lap @ x - b) / np.linalg.norm(b)
    if res > 1e-8:
        return "FAIL", f"sparse solve residual too large ({res:.1e})"
    return "PASS", f"scipy {scipy.__version__} (sparse solve ok)"


def check_matplotlib():
    import matplotlib
    matplotlib.use("Agg")  # no windows pop up during the check
    import matplotlib.pyplot as plt
    versions["matplotlib"] = matplotlib.__version__
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 4])
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test.png")
        fig.savefig(path)
        ok = os.path.getsize(path) > 0
    plt.close(fig)
    if not ok:
        return "FAIL", "could not write a figure"
    return "PASS", f"matplotlib {matplotlib.__version__} (figure ok)"


def check_sklearn():
    import sklearn
    from sklearn.datasets import make_blobs
    from sklearn.cluster import KMeans
    versions["scikit-learn"] = sklearn.__version__
    # two well separated clusters; k-means must recover them
    x, y = make_blobs(n_samples=100, centers=[(0, 0), (10, 10)], random_state=0)
    labels = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(x)
    if not (all(labels == y) or all(labels == 1 - y)):
        return "FAIL", "k-means did not find two well separated clusters"
    return "PASS", f"scikit-learn {sklearn.__version__} (k-means ok)"


def check_torch():
    import torch
    versions["torch"] = torch.__version__
    torch.manual_seed(0)

    # automatic differentiation: d/dx sum(x^2) = 2x
    x = torch.randn(10, requires_grad=True)
    (x ** 2).sum().backward()
    if not torch.allclose(x.grad, 2 * x.detach()):
        return "FAIL", "automatic differentiation gave a wrong gradient"

    # a few training steps for a small linear model; the loss must decrease
    a = torch.randn(100, 5)
    y = a @ torch.randn(5, 1)
    model = torch.nn.Linear(5, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    losses = []
    for _ in range(20):
        opt.zero_grad()
        loss = ((model(a) - y) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    if not losses[-1] < losses[0]:
        return "FAIL", "training a small model did not reduce the loss"
    return "PASS", f"torch {torch.__version__} (autograd and training ok)"


def check_mnist():
    import torchvision
    from torchvision import datasets
    versions["torchvision"] = torchvision.__version__
    if "--skip-download" in sys.argv:
        return "WARN", f"torchvision {torchvision.__version__}; MNIST download skipped"
    train = datasets.MNIST(root=DATADIR, train=True, download=True)
    test = datasets.MNIST(root=DATADIR, train=False, download=True)
    if len(train) != 60000 or len(test) != 10000:
        return "FAIL", "MNIST data set is incomplete; delete data/MNIST and run again"
    return "PASS", f"torchvision {torchvision.__version__} (MNIST stored in {DATADIR})"


def main():
    run_check("python", check_python)
    run_check("numpy", check_numpy)
    run_check("scipy", check_scipy)
    run_check("matplotlib", check_matplotlib)
    run_check("scikit-learn", check_sklearn)
    run_check("torch", check_torch)
    run_check("torchvision and MNIST data", check_mnist)

    nfail = sum(status == "FAIL" for _, status, _ in results)
    nwarn = sum(status == "WARN" for _, status, _ in results)

    print("\n" + "=" * 70)
    print("summary (copy everything below this line into an email if needed)")
    print("=" * 70)
    for name, status, msg in results:
        print(f"[{status}] {name}: {msg}")
    print(f"system: {platform.platform()}")
    print(f"python executable: {sys.executable}")
    print("=" * 70)
    if nfail == 0 and nwarn == 0:
        print("all checks passed: you are ready for the summer school")
    elif nfail == 0:
        print("no failures, but please read the warnings above")
    else:
        print(f"{nfail} check(s) failed: see SETUP.md for help")
        if any("No module named" in msg for _, _, msg in results):
            print("hint: a package is missing; did you activate the virtual environment")
            print("      and run 'python -m pip install -r requirements.txt'?")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())


###########################################################
# This code is part of the python toolbox termed
#
# CHAMELEON --- Computational and mAthematical MEthods in
# machine LEarning, Optimization and iNference
#
# For details see https://github.com/andreasmang/chameleon
###########################################################
