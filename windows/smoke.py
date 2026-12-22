"""Run from the installed calculator folder with its own interpreter."""
from pathlib import Path
import sys
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path.cwd()))
assert Path("rust-ui/web/xrd_ui.wasm").read_bytes()[:4] == b"\0asm"
for script in ("app.py", "prdf_app.py"):
    app = AppTest.from_file(str(Path.cwd() / script), default_timeout=120).run()
    assert not app.exception, app.exception
    if script == "app.py":
        app.button(key="load_example_btn").click().run()
        assert not app.exception, app.exception
        assert app.session_state["raw_patterns"]["SrTiO3.cif"]["raw_x"].size
