# End-to-end LLM eval of two news configs (evals/configs/<name>.yaml).
#   make eval WEEK=12 A=bm25 B=recency    samples, labels, report, recheck
#   make report WEEK=12 SCORING=my.yaml   rescore the stored labels, no LLM calls
#   make agreement / make approval        hand checks (interactive)

WEEK ?=
N ?= 30
SEED ?= 0
A ?= bm25
B ?= recency
# Pairs re-labeled for judge reliability; 0 skips it.
RECHECK ?= 5
# How many items (agreement) or players (approval) to review.
CHECK_N ?= 20
SCORING ?= evals/scoring.yaml
# SYNC=1 makes concurrent calls instead of a Message Batch.
SYNC ?=
PY ?= python

$(if $(WEEK),,$(error WEEK is required, e.g. make eval WEEK=12))

# Samples are pinned to when they were generated, so they're made once and reused.
SAMPLES := evals/runs/w$(WEEK)-n$(N)-seed$(SEED).jsonl
RUN := evals/runs/w$(WEEK)-n$(N)-seed$(SEED)-$(A)-vs-$(B)

.PHONY: eval samples report agreement approval

eval: $(SAMPLES)
	$(PY) -m evals.llm_judge $(SAMPLES) -a evals/configs/$(A).yaml -b evals/configs/$(B).yaml \
		-o $(RUN) --recheck $(RECHECK) $(if $(SYNC),--sync)

samples: $(SAMPLES)

$(SAMPLES):
	$(PY) -m evals.generate --week $(WEEK) -n $(N) --seed $(SEED) -o $@

report:
	$(PY) -m evals.llm_judge.report $(RUN) --scoring $(SCORING)

agreement:
	$(PY) -m evals.llm_judge.agreement $(RUN) -n $(CHECK_N)

approval:
	$(PY) -m evals.llm_judge.approval $(RUN) -n $(CHECK_N) --scoring $(SCORING)
