uv commands:

uv can replace pip install, venv, pipx

mkdir <uv-project>
cd <uv-project>

#Initialize uv
uv init

#Add the requirements
uv add <library>

uv run main.py (or <your-program-name.py>)

-----------

Other useful commands
uv sync

uv init --lib option to package python distribution
uvx to run command line tools like ruff


----

uv files:

project.toml: contains the dependencies
uv.lock: detailed list of all the downloaded files
