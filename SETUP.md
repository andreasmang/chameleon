# Setting up your laptop for the ChAMELEON summer school

All hands-on sessions run on your own laptop (Windows, macOS, or Linux). There is no computing cluster, so please set up your laptop **at least one week before the summer school** and run the setup check at the end of this page. It takes about 15 minutes.

You need:
- about 3 GB of free disk space
- Python 3.12 (recommended; Python 3.10 or newer works)
- an internet connection (only for the setup)


## 1. Install Python

- **Windows / macOS:** download Python 3.12 from [python.org](https://www.python.org/downloads/). On Windows, tick **"Add python.exe to PATH"** in the installer.
- **Linux:** use your package manager (e.g., `sudo apt install python3 python3-venv`).
- If you already use Anaconda or Miniconda, you can use it instead: create an environment with `conda create -n chameleon python=3.12`, activate it with `conda activate chameleon`, and continue with step 2 (skip step 3).


## 2. Get the code

Either clone the repository

```
git clone https://github.com/andreasmang/chameleon.git
```

or download it as a zip file from [GitHub](https://github.com/andreasmang/chameleon) (green **Code** button, then **Download ZIP**) and unpack it. We will add material during the summer school; with `git`, you can update with `git pull`.


## 3. Create a virtual environment

A virtual environment keeps the packages for the summer school separate from everything else on your computer. Open a terminal (Windows: PowerShell) in the folder `chameleon` and run:

**macOS / Linux**
```
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**
```
py -3.12 -m venv .venv
.venv\Scripts\activate
```

Your prompt now starts with `(.venv)`. You need to activate the environment again (second line above) every time you open a new terminal.


## 4. Install the packages

**macOS / Windows**
```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux:** install the CPU version of PyTorch first. This avoids downloading several gigabytes of GPU libraries you do not need:
```
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```


## 5. Run the setup check

```
python check_setup.py
```

The script checks Python and all packages, runs a few small computations, and downloads the MNIST data set into the folder `data/`. If it ends with **"all checks passed"**, you are ready.

If a check fails, try the tips below. If that does not help, email the summary printed at the end of the check to andreas.mang@tufts.edu. There will also be a setup help desk on Monday morning from 8:30 AM.


## Troubleshooting

- **`python` or `py` is not found (Windows):** reinstall Python and tick "Add python.exe to PATH".
- **PowerShell refuses to run `.venv\Scripts\activate`:** run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.
- **The MNIST download fails:** check your internet connection and run `python check_setup.py` again; it continues where it stopped.
- **Nothing works:** you can run the code in [Google Colab](https://colab.research.google.com) in your browser (free Google account needed). NumPy, SciPy, Matplotlib, scikit-learn, and PyTorch are preinstalled there.


## During the summer school

- Activate the environment in every new terminal (`source .venv/bin/activate` or `.venv\Scripts\activate`).
- Run scripts from the top folder of the repository (e.g., `python xmpl/linear_regression.py`); the scripts look for data in `data/`.
