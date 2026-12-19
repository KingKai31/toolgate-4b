# Every number in every table in this repo is produced by one of these targets.
# If a table disagrees with results/, results/ is right and the table is stale.

PY := python3
EPS := 0.02          # non-inferiority margin, declared here so it cannot be
                     # chosen after seeing results

.PHONY: all gold floor test reproduce validate contamination clean

## reproduce: everything that needs no GPU and no training run
reproduce: test gold floor
	@echo
	@echo "Reproduced: frozen eval set -> scorer format -> baseline floor."
	@echo "Headline tables: results/baselines/"

## test: harness self-test and row-filter fixture
verify:
	$(PY) scripts/verify_eval_set.py

test: verify
	$(PY) -m tests.test_eval
	@echo "--- row filter against its fixture (expect 4 kept, 9 rejected) ---"
	-@$(PY) scripts/validate_rows.py --in tests/validator_fixture.jsonl \
		--out /tmp/_fx.jsonl --rejected /tmp/_fxrej.jsonl

## gold: frozen eval set -> scorer format
gold:
	$(PY) scripts/build_gold.py

## floor: degenerate + rule-based baselines, scored
floor: gold
	$(PY) scripts/baselines.py
	$(PY) -m eval.run_eval --gold eval/gold.jsonl \
		--pred results/baselines/pred_always_call.jsonl \
		       results/baselines/pred_always_clarify.jsonl \
		       results/baselines/pred_always_refuse.jsonl \
		       results/baselines/pred_rules.jsonl \
		--baseline always_call --epsilon $(EPS) \
		--out-json results/baselines/report.json \
		--out-csv  results/baselines/per_item.csv
	$(PY) scripts/kind_report.py | tee results/baselines/kind_report.txt
	$(PY) scripts/score_turn_end.py --pred results/baselines/turnend_*.jsonl \
		--out-json results/baselines/turn_end.json

## validate: filter generated rows (needs data/generated/raw.jsonl)
validate:
	$(PY) scripts/validate_rows.py --in data/generated/raw.jsonl \
		--out data/final/train.jsonl --rejected data/rejected/rejected.jsonl

## contamination: fail the build if training shares surface with the eval set
contamination:
	$(PY) scripts/contamination_check.py --train data/final/train.jsonl \
		--eval-tools eval/toolpool_eval.json --eval-set eval/eval_set.jsonl

clean:
	rm -rf results/baselines/pred_*.jsonl results/baselines/turnend_*.jsonl \
	       __pycache__ */__pycache__
