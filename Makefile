# Entry points of the repository. See README.md for what each step needs and how long it takes.
PYTHON ?= python
WORKERS ?= 8
HEAVY_WORKERS ?= 2
FORCE ?= 0

.PHONY: displays simulation-summary maestro-summary test simulation maestro-data maestro-pretrain maestro-flow \
        maestro-runs

displays:            ## figures and tables, from the tables in results/ (seconds)
	$(PYTHON) -m experiments.simulation.make_displays
	$(PYTHON) -m experiments.maestro.make_displays

simulation-summary:  ## tables in results/simulation, from the raw outputs in raw/simulation
	$(PYTHON) -m experiments.simulation.summarize

maestro-summary:     ## tables in results/maestro, from results/maestro/runs and the data in data/maestro
	$(PYTHON) -m experiments.maestro.analyze

test:                ## checks on small instances (about a minute)
	$(PYTHON) -m pytest shape/tests tests -q

simulation:          ## all tasks of the simulation study (CPU): WORKERS at a time, the memory-heavy ones HEAVY_WORKERS
	mkdir -p raw
	$(PYTHON) -m experiments.simulation.tasks all --memory light > raw/simulation_tasks.txt
	$(PYTHON) -m experiments.simulation.tasks all --memory heavy > raw/simulation_heavy_tasks.txt
	$(PYTHON) -m experiments.run_tasks raw/simulation_tasks.txt --workers $(WORKERS) --pin
	$(PYTHON) -m experiments.run_tasks raw/simulation_heavy_tasks.txt --workers $(HEAVY_WORKERS) --pin

maestro-data:        ## tokenize MAESTRO and draw the samples; needs MAESTRO_ZIP=path/to/maestro-v2.0.0-midi.zip
	$(PYTHON) -m experiments.maestro.prepare_data --maestro-zip $(MAESTRO_ZIP)

maestro-pretrain:    ## pretrain the Music Transformer on the pretraining pool (GPU)
	$(PYTHON) -m experiments.maestro.pretrain --out raw/maestro/pretrain

maestro-flow:        ## fix the step size and record the training curve (GPU)
	$(PYTHON) -m experiments.maestro.flow_setup --body raw/maestro/pretrain/body.pt --out results/maestro

maestro-runs:        ## the base run, the twelve reweighted runs and the half-step check (GPU); FORCE=1 runs again
	PYTHON=$(PYTHON) FORCE=$(FORCE) bash experiments/maestro/run_all.sh
