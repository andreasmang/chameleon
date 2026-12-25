<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/chameleon-logo-dark.svg">
  <img src="assets/chameleon-logo.svg" alt="CHAMELEON logo: a curled-up chameleon in rainbow colors" width="220">
</picture>

**<ins>C</ins>omputational and mat<ins>H</ins>em<ins>A</ins>tical <ins>ME</ins>thods in machine <ins>LE</ins>arning, <ins>O</ins>ptimization and i<ins>N</ins>ference**

Code templates that accompany the lectures and the summer school of the same name,
developed by [Andreas Mang](https://andreasmang.github.io), Department of Mathematics,
Tufts University. For dates and more information, see the
[CHAMELEON website](https://andreasmang.github.io/chameleonline).

## Participants of the summer school

Please follow the instructions in [`SETUP.md`](SETUP.md) to set up your laptop and run
`check_setup.py` **at least one week before the summer school**.

## Getting set up

[`SETUP.md`](SETUP.md) has step-by-step instructions for Windows, macOS, and Linux. In
short, if you already have Python (3.12 is recommended; 3.10 or newer works):

```sh
git clone https://github.com/andreasmang/chameleon.git
cd chameleon
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_setup.py
```

The packages are `numpy`, `scipy`, `matplotlib`, `scikit-learn`, `torch`, and
`torchvision`.

## Running the code

Run the scripts from the top folder of the repository, for example:

```sh
python xmpl/linear_regression.py
```

## What is in it

| Script                                  | Topic                                                              |
|-----------------------------------------|--------------------------------------------------------------------|
| `xmpl/linear_regression.py`             | linear regression with scikit-learn                                |
| `xmpl/logistic_regression.py`           | logistic regression and its decision boundary                      |
| `xmpl/quadopt_cond.py`                  | random quadratic problems with a given condition number            |
| `xmpl/gen_data_matcomp.py`              | test data for matrix completion                                    |
| `clustering/run_kmeans_clustering.py`   | k-means clustering                                                 |
| `optimization/LineSearchOpt.py`         | gradient descent and Newton's method with line search (a class used by the scripts below) |
| `optimization/rlsq_deriv_check.py`      | derivative check for regularized least squares                     |
| `optimization/rlsq_cvx_check.py`        | convexity check for regularized least squares                      |
| `learning/run_mlp_mnist.py`             | neural network that classifies handwritten digits (MNIST), in PyTorch |

## Contact

Prof. Dr. Andreas Mang, <andreas.mang@tufts.edu>
