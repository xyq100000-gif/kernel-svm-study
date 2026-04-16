PYTHON ?= python
ION_MAT ?= data/ion.mat
SEED ?= 7
REPEATS ?= 5
REPEAT_INDEX ?= 0
SYNTH_SEEDS ?= 7 11 13 17

.PHONY: test synthetic synthetic-repeated real real-one aggregate-real rff reports full clean aggregate-synthetic

test:
	pytest -q

synthetic:
	$(PYTHON) scripts/run_synthetic.py --seed $(SEED)

synthetic-repeated:
	$(PYTHON) scripts/run_synthetic_repeated.py --seeds $(SYNTH_SEEDS)

aggregate-synthetic:
	$(PYTHON) scripts/aggregate_synthetic_seeds.py

real:
	$(PYTHON) scripts/run_real_benchmarks.py --ion-mat-path $(ION_MAT) --repeats $(REPEATS) --seed $(SEED)

real-one:
	$(PYTHON) scripts/run_real_one_repeat.py --repeat-index $(REPEAT_INDEX) --seed $(SEED) --ion-mat-path $(ION_MAT) --output-path results/tables/chunk_real_repeat_$(REPEAT_INDEX).csv

aggregate-real:
	$(PYTHON) scripts/aggregate_real_repeats.py

rff:
	$(PYTHON) scripts/run_rff_scaling.py --ion-mat-path $(ION_MAT) --seed $(SEED)

reports:
	$(PYTHON) scripts/make_real_benchmark_report.py --summary-csv results/tables/real_benchmark_summary.csv --tables-dir results/tables --figures-dir results/figures
	$(PYTHON) scripts/make_additional_reports.py --results-dir results

full:
	$(PYTHON) scripts/run_full_pipeline.py --ion-mat-path $(ION_MAT) --repeats $(REPEATS) --seed $(SEED)

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .pytest_cache
