"""Eval files on disk: samples files, and run directories (meta.json once, records as JSONL)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from evals.core.models import (
    ApprovalJudgment,
    EvalSample,
    ItemAgreement,
    Judgment,
    RunMeta,
    SampleLabels,
)
from ffassistant.config import REPO_ROOT

_META = "meta.json"
_JUDGMENTS = "judgments.jsonl"
_LABELS = "labels.jsonl"
_AGREEMENTS = "agreement.jsonl"
_APPROVALS = "approval.jsonl"
_BATCH = "batch_id"
_SAMPLES = "samples.jsonl"
_PROVENANCE = {"commit", "dirty"}  # where the run was made, not what it compares
RUNS_DIR = REPO_ROOT / "evals" / "data" / "runs"


def _read_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [model.model_validate_json(line) for line in lines if line.strip()]


def _append_jsonl(path: Path, records: list[BaseModel]) -> None:
    # Flushed per record so a crash keeps everything written so far.
    with path.open("a", encoding="utf-8") as out:
        for record in records:
            out.write(record.model_dump_json() + "\n")
            out.flush()


def spec_run_dir(spec_path: Path) -> Path:
    """Where a spec's run lives: evals/data/runs/<spec file name>."""
    return RUNS_DIR / spec_path.stem


def samples_path(run_dir: Path) -> Path:
    """The samples file a spec's run draws once and keeps beside its records."""
    return run_dir / _SAMPLES


def load_samples(path: Path) -> list[EvalSample]:
    """The samples in a file written by write_samples."""
    return _read_jsonl(path, EvalSample)


def write_samples(path: Path, samples: list[EvalSample]) -> None:
    """Writes a samples file, replacing any existing one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(s.model_dump_json() + "\n" for s in samples), encoding="utf-8")


class RunStore:
    """One run directory: its meta, human judgments or LLM labels, hand checks, and in-flight batch."""

    def __init__(self, run_dir: Path, meta: RunMeta):
        self.dir = run_dir
        self.meta = meta

    @classmethod
    def create(cls, run_dir: Path, meta: RunMeta) -> RunStore:
        """Starts a run, or resumes one (keeping its recorded commit); raises if the existing run compares
        something else."""
        if (run_dir / _META).exists():
            store = cls.open(run_dir)
            if store.meta.model_dump(exclude=_PROVENANCE) != meta.model_dump(exclude=_PROVENANCE):
                raise ValueError(f"{run_dir} is a run of {store.meta}; use a new run directory")
            return store
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / _META).write_text(meta.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return cls(run_dir, meta)

    @classmethod
    def open(cls, run_dir: Path) -> RunStore:
        """An existing run."""
        meta = RunMeta.model_validate_json((run_dir / _META).read_text(encoding="utf-8"))
        return cls(run_dir, meta)

    def samples(self) -> list[EvalSample]:
        """The samples file this run was made from."""
        return load_samples(Path(self.meta.samples))

    def judgments(self) -> list[Judgment]:
        return _read_jsonl(self.dir / _JUDGMENTS, Judgment)

    def append_judgments(self, records: list[Judgment]) -> None:
        _append_jsonl(self.dir / _JUDGMENTS, records)

    def labels(self) -> list[SampleLabels]:
        return _read_jsonl(self.dir / _LABELS, SampleLabels)

    def append_labels(self, records: list[SampleLabels]) -> None:
        _append_jsonl(self.dir / _LABELS, records)

    def agreements(self) -> list[ItemAgreement]:
        return _read_jsonl(self.dir / _AGREEMENTS, ItemAgreement)

    def append_agreements(self, records: list[ItemAgreement]) -> None:
        _append_jsonl(self.dir / _AGREEMENTS, records)

    def approvals(self) -> list[ApprovalJudgment]:
        return _read_jsonl(self.dir / _APPROVALS, ApprovalJudgment)

    def append_approvals(self, records: list[ApprovalJudgment]) -> None:
        _append_jsonl(self.dir / _APPROVALS, records)

    @property
    def batch_file(self) -> Path:
        """Where a provider batch records its id while in flight, so a rerun can resume it."""
        return self.dir / _BATCH
