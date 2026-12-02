# Remaining to-dos (only you can do these)

The code, tests, experiments and write-up are done. All 16 tests pass and
`results/metrics.csv` is generated. Left for you:

1. **Set up once:** `python3 -m venv .venv && source .venv/bin/activate &&
   pip install -r requirements.txt && pip install -e .`, then run `pytest` and
   `python scripts/evaluate.py` yourself to check everything works on your machine.
2. **Read `STUDY_NOTES.md`** before any interview that might mention this project.
3. **Ask your supervisor** whether the call table can be public (see `data/README.md`).
   The data folder is git-ignored either way.
4. **Put it on GitHub:** `git init && git add . && git commit -m "Python port of bat-call pipeline"`,
   create a repo on GitHub, then push. Add the link to your CV header.
5. **Optional:** if you can get the 27 Bodnant `.wav` files, put them in
   `data/Bodnant/` and run `python scripts/run_detection.py` to check the detector
   finds 526 calls, like MATLAB did.
