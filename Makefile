# LLM eval of the configs in a stored spec (evals/data/specs/<name>.yaml); the run lives in evals/data/runs/<name>.
#   make eval SPEC=rankers              draw samples once, label, report, recheck (SYNC=1, FULL=1)
#   make report SPEC=rankers            rescore the stored labels, no LLM calls (SCORING=, FULL=1)
#   make agreement / make approval SPEC=rankers   hand checks (interactive)

SPEC ?=
# How many items (agreement) or players (approval) to review.
CHECK_N ?= 20
# PER_CATEGORY=N makes agreement check N items of each judge category instead of CHECK_N random ones.
PER_CATEGORY ?=
# Scoring files; make report adds a sensitivity table when given several (SCORING="a.yaml b.yaml").
SCORING ?= evals/data/scoring.yaml
# SYNC=1 makes concurrent calls instead of a Message Batch.
SYNC ?=
# FULL=1 reports every pair of configs, not just each against the first.
FULL ?=
PY ?= python

$(if $(SPEC),,$(error SPEC is required, e.g. make eval SPEC=rankers))

RUN := evals/data/runs/$(SPEC)

.PHONY: eval report agreement approval

eval:
	$(PY) -m evals.llm_judge evals/data/specs/$(SPEC).yaml $(if $(SYNC),--sync) $(if $(FULL),--full)

report:
	$(PY) -m evals.llm_judge.report $(RUN) $(foreach file,$(SCORING),--scoring $(file)) $(if $(FULL),--full)

agreement:
	$(PY) -m evals.llm_judge.agreement $(RUN) $(if $(PER_CATEGORY),--per-category $(PER_CATEGORY),-n $(CHECK_N))

approval:
	$(PY) -m evals.llm_judge.approval $(RUN) -n $(CHECK_N) --scoring $(firstword $(SCORING))
