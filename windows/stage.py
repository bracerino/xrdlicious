"""Stage a private 64-bit CPython installation for the per-user installer."""
from pathlib import Path
import shutil
import subprocess
import sys

repo = Path(__file__).resolve().parents[1]
stage = repo / "windows/stage"
runtime = stage / "runtime"
app = stage / "calculator"
if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
    raise SystemExit("Build on Windows with CPython 3.12 x64.")
if stage.exists():
    raise SystemExit("Choose a clean checkout without windows/stage.")
runtime.mkdir(parents=True)
app.mkdir()
base = Path(sys.base_prefix)
for pattern in ("python.exe", "*.dll", "LICENSE.txt"):
    for file in base.glob(pattern):
        shutil.copy2(file, runtime)
for name in ("Lib", "DLLs", "tcl"):
    if (base / name).is_dir():
        shutil.copytree(base / name, runtime / name,
                        ignore=shutil.ignore_patterns("site-packages", "__pycache__"))
for file in repo.glob("*.py"):
    shutil.copy2(file, app)
for name in ("LICENSE", "CITATION.cff", "requirements.txt"):
    shutil.copy2(repo / name, app)
for name in ("more_funct", "images", "Illu_images", "icon", "examples", "rust-ui/web"):
    shutil.copytree(repo / name, app / name, ignore=shutil.ignore_patterns("__pycache__"))
(app / ".streamlit").mkdir()
shutil.copy2(repo / ".streamlit/config.toml", app / ".streamlit")
subprocess.run([sys.executable, "-m", "pip", "install", "--no-compile",
                "--target", runtime / "Lib/site-packages", "-r", repo / "requirements.txt"],
               check=True)
subprocess.run(["rustc", "--edition=2021", "-O", repo / "windows/launcher.rs",
                "-o", stage / "XRDlicious.exe"], check=True)
