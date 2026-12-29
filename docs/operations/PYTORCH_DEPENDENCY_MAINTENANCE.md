# PyTorch dependency maintenance

`torch` and `torchvision` are excluded from pip Dependabot updates because
they are pinned as a matched CPU pair from the PyTorch CPU index; updating
one alone breaks compatibility. They must be updated together, manually:

1. Check security advisories for both packages monthly.
2. Pick a compatible pair from official PyTorch release metadata.
3. Update both pins together in backend requirements/lock files.
4. Fresh-install in a clean venv and verify CPU import:
   `python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"`
5. Run image tests: `python -m pytest backend/tests -k image -q`
6. Record versions, date, and test results in the change description.
