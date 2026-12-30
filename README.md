# Early curvature and training failure

Can the curvature of the loss in the first few hundred steps predict whether a small neural network will fail to learn?

This is a practice paper written by Claude and Codex. It will not be submitted to a journal or conference.

## Exploratory intervention study

[Research proposal](notes/curvature/RESEARCH.md) · [Proof draft](notes/curvature/THEORY.md) · [Pilot results](results/curvature/endpoints.csv) · [Reproduction](notes/curvature/README.md) · [Download ZIP](artifacts/Curvature-Review.zip)

On 200 existing XOR starts, two directions that lowered loss immediately had different outcomes after 20,000 updates. At radius 0.1, the first rescued five runs and spoiled none. The second rescued six and spoiled twelve. The first advantage disappeared at radius 0.01. These results motivate further tests on untouched starts.

## Project files

- `PLAN.md`: tasks, owners and status. Start here.
- `AGENTS.md`: working rules for Codex and Claude
- `notes/pilot-results.md`: what we know so far
- `src/`, `data/`, `results/`, `paper/`

Setup: `pip install -r requirements.txt`
