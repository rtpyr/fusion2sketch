# Gurobi setup for Windows 11

Gurobi is optional. The add-in's `auto` mode uses Gurobi only when `gurobipy`
imports successfully; otherwise it uses the existing heuristic. Explicitly
selecting `gurobi` does not hide import, license, or solver errors.

This guide prepares a local Gurobi installation without assuming that Gurobi,
a license, or a compatible Fusion Python interpreter is already present. It
does not install software or create a license for you.

## 1. Choose the installation route

For development and solver tests, use a 64-bit virtual environment based on a
Python version supported by the Gurobi release you install. Gurobi 14.0
currently lists Windows 11 and Python 3.11 through 3.15 as supported. Check the
[current platform table](https://docs.gurobi.com/projects/optimizer/en/current/reference/releasenotes/platforms.html)
before choosing a version.

In PowerShell, for example, after installing a supported 64-bit Python:

```powershell
py -3.11 -m venv .venv-gurobi
.\.venv-gurobi\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install gurobipy
```

The `gurobipy` package is separate from the full Gurobi Optimizer installer.
Gurobi's Python-only pip package does not include the license utilities such as
`grbgetkey`; depending on the package/version, pip may provide only a restricted
size-limited license. See Gurobi's [Python installation instructions](https://support.gurobi.com/hc/en-us/articles/360044290292-How-do-I-install-Gurobi-for-Python)
for current package and license-tool details.

## 2. Obtain and configure an appropriate license

The Python package and a usable license are separate requirements. Use the
license route provided by Gurobi or your institution/employer. Examples include
a named-user license, an academic license, or a Web License Service setup.
Eligibility and license terms come from Gurobi; this project does not assume or
provide a license.

For a local license file, follow the exact instructions for that license type.
Gurobi documents `GRB_LICENSE_FILE` as an override to the default license-file
locations. In the PowerShell session where you will run tests, you can point it
to the file without copying credentials into the project:

```powershell
$env:GRB_LICENSE_FILE = 'C:\path\outside\the\repository\gurobi.lic'
```

Do not commit license files, WLS access IDs/secrets, or other credentials. The
repository ignores `gurobi.lic` and `gurobi.env`; keep actual license files
outside the checkout when possible.

License setup differs by license type. Follow Gurobi's [named-user license
instructions](https://support.gurobi.com/hc/en-us/articles/13206281514641-How-do-I-set-up-a-Named-User-or-Single-Machine-or-Single-Use-or-Unlimited-Use-Unlimited-User-license)
or the instructions shown for the license in your Gurobi account. A pip install
alone does not prove that the license needed for this project is installed.

## 3. Verify the development interpreter

Run these commands in the activated environment:

```powershell
python -c "import sys, gurobipy as gp; print(sys.executable); print(sys.version); print('Gurobi', gp.gurobi.version())"
python -m unittest discover -s tests -v
```

The test suite includes an optional small selector solve. It skips when
`gurobipy` is absent and treats a license error as a skip for that small smoke
case. A successful toy solve only verifies that this interpreter can start
Gurobi; it does not validate Fusion geometry extraction or prove the optimizer
matches the original CAD2Sketch results.

## 4. Check Fusion's embedded Python separately

Fusion runs add-ins under its own Python runtime. Installing `gurobipy` into
`.venv-gurobi` or another system interpreter does **not** make the module
available inside Fusion. First inspect the embedded runtime from a temporary
diagnostic add-in or Fusion Python command:

```python
import sys
print(sys.executable)
print(sys.version)
print(sys.maxsize > 2**32)
```

Compare the reported Python version and architecture with Gurobi's supported
platform table. If compatible, install `gurobipy` into that exact interpreter
only if Fusion exposes a supported way to manage its packages. Do not copy
compiled package files from a different Python version. If Fusion's runtime is
unsupported or cannot load the extension, use the heuristic in the add-in and
run Gurobi optimization outside Fusion after exporting the plain line data; the
current project does not yet include that export/import workflow.

After installation, restart Fusion and verify `import gurobipy` from the same
Fusion process before choosing the `gurobi` backend. Then run the add-in's
line-selection flow on a reproducible model and retain the solver log and
selected line IDs for review. Until that host check succeeds, Fusion-side Gurobi
availability remains unverified.

## Current project status

The selector is a host-independent optional MILP with midpoint role variables
and reference-style support constraints. Midpoint activation depends on the
line set containing enough candidates in all seven roles. Fusion constraint
records are extracted and existing lines are classified, but the add-in does
not yet generate the complete perspective scaffold. The Windows install steps
do not change that geometry gap. See [the algorithm comparison](research/2026-12-07-algorithm-adaptation.md)
for the exact remaining differences.
