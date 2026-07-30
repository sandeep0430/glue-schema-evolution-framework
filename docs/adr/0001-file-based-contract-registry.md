# ADR 0001: A file based contract registry with an explicit per field compatibility policy

## Status

Accepted, 2025. Implemented in `src/schema_guard/contracts.py`.

## Context

The framework needs somewhere to record what each source dataset is supposed to look like,
and it needs that record to be versioned, because the question people actually ask during
an incident is "what did this table look like in March, when the report was still right?".

Three constraints shaped the decision.

1. The project must run with zero cloud credentials. A reviewer clones the repo and runs
   `make demo`. Anything that needs a server to be up first fails that test.
2. The interesting judgements are per field, not per dataset. `amount_usd` feeding the
   revenue report deserves stricter treatment than a free text note column that nobody
   aggregates. A single dataset level compatibility setting cannot express that.
3. Contract changes need review. An analyst should be able to see, in a pull request diff,
   that `payment_method` lost its `downstream_reports` annotation and ask why.

## Options considered

**Confluent Schema Registry.** The obvious choice if the data were on Kafka. Rejected:
it is a server, so it violates the zero credentials constraint outright; its compatibility
setting is per subject rather than per field; and its notion of a schema is Avro, which
has no room for "this column feeds these three reports" or "this column is in dollars".
Adding a service dependency to a batch analytics pipeline that has no streaming component
is a large cost for a feature set that is mostly not the one needed here.

**Schema on read, that is no registry at all.** Land everything as text and let each
downstream model cast. Rejected because it is precisely the failure this project exists to
stop. With no declared types the framework has nothing to compare a batch against, so a
currency switch, a dropped column and a duplicated key all land silently and surface a
week later as a wrong number. The benchmark quantifies what that costs and what it buys:
the untyped baseline ingests a million rows about twice as fast (222,811 against 110,154
rows per second), and it accepts all 16,000 rows that the guarded path holds back.

**A table in the warehouse.** Store contracts in DuckDB now and Snowflake later. Rejected
for reviewability. A contract change becomes an UPDATE with no diff, no reviewer and no
history unless history is built by hand. It also inverts the dependency: the thing that
decides whether data may land would live inside the system the data lands in.

**Files in the repository, one immutable JSON document per dataset version.** Chosen.

## Decision

Contracts live at `contracts/<dataset>/vNNN.json`. Versions are immutable: evolution writes
a new file and never edits an old one, and `ContractRegistry.save` refuses to overwrite an
existing version unless explicitly told to.

Every field carries its own `compatibility` value drawn from BACKWARD, FORWARD, FULL and
NONE, falling back to the dataset default. The values keep their Confluent meaning, applied
to a batch rather than a message stream.

One deliberate departure from Avro semantics: a field that declares `downstream_reports`
can never be dropped silently, even where the pure BACKWARD rule would allow the deletion
because the field is nullable. Under Avro, dropping a nullable field is backward compatible
because a new reader can supply the default. In an analytics warehouse that "default" is
NULL, and a NULL in a column that a dashboard groups by does not raise an error; it quietly
changes the number. Making that case breaking is the whole point of the tool, so the
annotation is enforced rather than documented.

Types are declared with a small logical lattice (`src/schema_guard/types.py`) rather than
raw JSON Schema types, because JSON Schema cannot express int32 against int64 or
VARCHAR(20) against VARCHAR(64), and those distinctions are exactly what decides safe
versus breaking.

## Consequences

Positive:

- Contract changes are reviewed as diffs by people, in the same pull request as the model
  change that motivated them.
- Full history is on disk, so `schema-guard ddl --dataset X --version 3` reconstructs
  exactly what the table looked like then.
- No server, no credentials, no network. The test suite creates a registry in a temp
  directory and the whole pipeline follows it.
- Per field policy makes the strictness proportional to the consequence.

Negative, and accepted:

- There is no cross process locking. Two ingest jobs evolving the same dataset at the same
  moment can both compute version N+1 and one will lose, because `save` refuses to
  overwrite. That is a loud failure rather than a silent one, but it is still a failure.
  The mitigation for a real deployment is to serialise ingestion per dataset, which is
  what an Airflow DAG with a per dataset task already does.
- The registry is only as good as the repository it lives in. If contracts are edited
  directly on a scheduler host rather than through the repo, the audit trail is worthless.
- Nothing here validates that `downstream_reports` names a real report. It is an
  annotation, honoured by this framework, not a foreign key to a catalogue.
- Scaling to thousands of datasets would make the directory unwieldy and the reviews
  meaningless. The trigger to revisit is roughly two hundred datasets or the first time a
  contract change needs an approver outside the data team.
