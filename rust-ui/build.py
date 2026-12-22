"""Build the shared browser/Streamlit component and stage a Pages site."""
from pathlib import Path
import shutil
import subprocess

root = Path(__file__).resolve().parent
target = root / "target"
web = root / "web"
subprocess.run(["cargo", "build", "--locked", "--release", "--target",
                "wasm32-unknown-unknown", "--target-dir", target], cwd=root, check=True)
shutil.copyfile(target / "wasm32-unknown-unknown/release/xrd_ui.wasm", web / "xrd_ui.wasm")
site = target / "site"
shutil.copytree(web, site, dirs_exist_ok=True)
shutil.copytree(root.parent / "examples", site / "examples", dirs_exist_ok=True)
shutil.copyfile(root.parent / "LICENSE", site / "LICENSE")
