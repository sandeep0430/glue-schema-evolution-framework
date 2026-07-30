"""Versioned schema contracts on disk, plus the compatibility policy that governs change.

A contract is a JSON document per dataset version, stored at
``<contract_dir>/<dataset>/v001.json``. Versions are immutable: evolving a contract writes
a new file and leaves history intact, which is what makes "what did this table look like
when that report was correct?" answerable without a database.

The compatibility values (BACKWARD, FORWARD, FULL, NONE) keep their Avro / Confluent
meaning but are evaluated per field against a *batch*, not a message stream:

* BACKWARD  consumers written against the previous contract must keep working, so adding
            optional fields and widening types are fine, dropping and narrowing are not.
* FORWARD   producers written against the previous contract must keep working, so dropping
            a field is fine, but adding a required field or widening past what an old
            reader can parse is not.
* FULL      both directions, which in practice means only optional additions.
* NONE      record the change, evolve, do not block. Reserved for scratch or opt out.

One deliberate departure from Avro is documented in ADR 0001: a field that declares
``downstream_reports`` can never be silently dropped, even when the pure BACKWARD rule
would allow it because the field is nullable. Nulling out a column that a dashboard reads
is the exact failure this project exists to prevent.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .types import TypeSpec

BACKWARD = "BACKWARD"
FORWARD = "FORWARD"
FULL = "FULL"
NONE = "NONE"

COMPATIBILITY_MODES = frozenset({BACKWARD, FORWARD, FULL, NONE})

_DATASET_RE = re.compile(r"^[a-z][a-z0-9_]{2,62}$")
_VERSION_RE = re.compile(r"^v(\d{3,})\.json$")


class ContractError(ValueError):
    """Raised when a contract document is malformed or a registry operation is invalid."""


@dataclass(frozen=True)
class FieldContract:
    """One column of a dataset contract."""

    name: str
    type: TypeSpec
    nullable: bool = True
    compatibility: str | None = None
    description: str = ""
    downstream_reports: tuple[str, ...] = ()
    unit: str = ""
    drift_check: bool = True

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ContractError("field name must be non empty")
        if self.compatibility is not None and self.compatibility not in COMPATIBILITY_MODES:
            raise ContractError(
                f"field {self.name!r}: compatibility {self.compatibility!r} "
                f"not in {sorted(COMPATIBILITY_MODES)}"
            )

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"name": self.name, **self.type.to_dict()}
        out["nullable"] = self.nullable
        if self.compatibility:
            out["compatibility"] = self.compatibility
        if self.description:
            out["description"] = self.description
        if self.downstream_reports:
            out["downstream_reports"] = list(self.downstream_reports)
        if self.unit:
            out["unit"] = self.unit
        if not self.drift_check:
            out["drift_check"] = False
        return out

    @classmethod
    def from_dict(cls, raw: dict) -> FieldContract:
        try:
            name = raw["name"]
            spec = TypeSpec(
                logical_type=raw["logical_type"],
                max_length=raw.get("max_length"),
                precision=raw.get("precision"),
                scale=raw.get("scale"),
            )
        except KeyError as exc:
            raise ContractError(f"field entry missing required key: {exc}") from exc
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
        return cls(
            name=name,
            type=spec,
            nullable=bool(raw.get("nullable", True)),
            compatibility=raw.get("compatibility"),
            description=raw.get("description", ""),
            downstream_reports=tuple(raw.get("downstream_reports", ())),
            unit=raw.get("unit", ""),
            drift_check=bool(raw.get("drift_check", True)),
        )


@dataclass(frozen=True)
class Contract:
    """An immutable dataset contract version."""

    dataset: str
    version: int
    fields: tuple[FieldContract, ...]
    primary_key: tuple[str, ...] = ()
    default_compatibility: str = BACKWARD
    description: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    evolved_from: int | None = None
    evolution_note: str = ""

    def __post_init__(self) -> None:
        if not _DATASET_RE.match(self.dataset):
            raise ContractError(
                f"dataset {self.dataset!r} must be lower snake case, 3 to 63 characters"
            )
        if self.version < 1:
            raise ContractError("contract version must start at 1")
        if self.default_compatibility not in COMPATIBILITY_MODES:
            raise ContractError(
                f"default_compatibility {self.default_compatibility!r} "
                f"not in {sorted(COMPATIBILITY_MODES)}"
            )
        names = [f.name for f in self.fields]
        if len(names) != len(set(names)):
            dupes = sorted({n for n in names if names.count(n) > 1})
            raise ContractError(f"duplicate field names in contract: {dupes}")
        missing = [k for k in self.primary_key if k not in names]
        if missing:
            raise ContractError(f"primary_key references unknown fields: {missing}")

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)

    def field(self, name: str) -> FieldContract | None:
        for f in self.fields:
            if f.name == name:
                return f
        return None

    def policy_for(self, name: str) -> str:
        f = self.field(name)
        if f is None or f.compatibility is None:
            return self.default_compatibility
        return f.compatibility

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "version": self.version,
            "created_at": self.created_at,
            "description": self.description,
            "primary_key": list(self.primary_key),
            "default_compatibility": self.default_compatibility,
            "evolved_from": self.evolved_from,
            "evolution_note": self.evolution_note,
            "fields": [f.to_dict() for f in self.fields],
        }

    @classmethod
    def from_dict(cls, raw: dict) -> Contract:
        try:
            return cls(
                dataset=raw["dataset"],
                version=int(raw["version"]),
                fields=tuple(FieldContract.from_dict(f) for f in raw["fields"]),
                primary_key=tuple(raw.get("primary_key", ())),
                default_compatibility=raw.get("default_compatibility", BACKWARD),
                description=raw.get("description", ""),
                created_at=raw.get("created_at", datetime.now(UTC).isoformat()),
                evolved_from=raw.get("evolved_from"),
                evolution_note=raw.get("evolution_note", ""),
            )
        except KeyError as exc:
            raise ContractError(f"contract missing required key: {exc}") from exc

    def with_fields(self, fields: tuple[FieldContract, ...], note: str) -> Contract:
        """Produce the next version of this contract. Never mutates the current one."""
        return Contract(
            dataset=self.dataset,
            version=self.version + 1,
            fields=fields,
            primary_key=self.primary_key,
            default_compatibility=self.default_compatibility,
            description=self.description,
            created_at=datetime.now(UTC).isoformat(),
            evolved_from=self.version,
            evolution_note=note,
        )


class ContractRegistry:
    """File backed registry. One directory per dataset, one JSON file per version."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _dataset_dir(self, dataset: str) -> Path:
        if not _DATASET_RE.match(dataset):
            raise ContractError(f"invalid dataset name {dataset!r}")
        return self.root / dataset

    def datasets(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def versions(self, dataset: str) -> list[int]:
        d = self._dataset_dir(dataset)
        if not d.exists():
            return []
        out = []
        for p in d.iterdir():
            m = _VERSION_RE.match(p.name)
            if m:
                out.append(int(m.group(1)))
        return sorted(out)

    def path_for(self, dataset: str, version: int) -> Path:
        return self._dataset_dir(dataset) / f"v{version:03d}.json"

    def exists(self, dataset: str) -> bool:
        return bool(self.versions(dataset))

    def load(self, dataset: str, version: int | None = None) -> Contract:
        versions = self.versions(dataset)
        if not versions:
            raise ContractError(f"no contract registered for dataset {dataset!r} under {self.root}")
        target = versions[-1] if version is None else version
        if target not in versions:
            raise ContractError(f"dataset {dataset!r} has no version {target}, have {versions}")
        path = self.path_for(dataset, target)
        try:
            raw = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ContractError(f"contract {path} is not valid JSON: {exc}") from exc
        contract = Contract.from_dict(raw)
        if contract.dataset != dataset:
            raise ContractError(
                f"contract at {path} declares dataset {contract.dataset!r}, expected {dataset!r}"
            )
        return contract

    def save(self, contract: Contract, overwrite: bool = False) -> Path:
        d = self._dataset_dir(contract.dataset)
        d.mkdir(parents=True, exist_ok=True)
        path = self.path_for(contract.dataset, contract.version)
        if path.exists() and not overwrite:
            raise ContractError(
                f"contract version {contract.version} for {contract.dataset!r} already exists "
                f"at {path}; versions are immutable, evolve to the next version instead"
            )
        path.write_text(json.dumps(contract.to_dict(), indent=2) + "\n")
        return path

    def reset(self, dataset: str) -> int:
        """Delete every version of a dataset's contract. Returns how many were removed.

        Re-registering v1 while v2 through v12 still sit in the directory leaves the
        registry incoherent: ``load`` returns the newest version, so a fresh registration
        would be shadowed by whatever the previous demo run evolved into. Registering
        with overwrite means "start this dataset again", so it starts again.
        """
        directory = self._dataset_dir(dataset)
        if not directory.exists():
            return 0
        removed = 0
        for version in self.versions(dataset):
            self.path_for(dataset, version).unlink()
            removed += 1
        return removed

    def history(self, dataset: str) -> list[Contract]:
        return [self.load(dataset, v) for v in self.versions(dataset)]
