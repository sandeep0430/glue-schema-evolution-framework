# ADR 0002: Quarantine and continue, not fail fast

## Status

Accepted, 2025. Implemented in `src/schema_guard/quarantine.py` and
`src/schema_guard/pipeline.py`.

This is the boring choice. There is nothing clever in a table of rejected rows with a
reason column. It is written down because the alternative looks more rigorous and is
worse, and because the honest cost of this decision needs to be on the record.

## Context

An ingest run hits two different kinds of problem, and they deserve different answers.

The first is a handful of bad rows in an otherwise fine batch: a null in a NOT NULL column,
an amount that arrived as `n/a`, a duplicated transaction id. In the demo feed this is
about 1.6 percent of every batch, which is not unusual for a CSV export from an operational
system.

The second is a change in the shape or meaning of the whole batch: a column disappeared, a
type changed, an amount column switched from dollars to cents. That is not a row problem
and it cannot be fixed row by row.

What both have in common is that the pipeline runs unattended, usually overnight, and the
person who will deal with the consequence is not watching.

## Options considered

**Fail fast on the first bad row.** Abort the batch, exit non zero, page somebody. Rejected.
Analytics ingestion is not a payment authorisation. Discarding 98.4 percent of good rows
because of the other 1.6 percent means every report is stale until a human intervenes, and
the practical result is that people add `--ignore-errors` within a month. A policy that
stops the line over a defect rate this small is a policy that gets switched off.

**Drop the bad rows silently and log a count.** The common default, and the reason so many
warehouses quietly under report. A count in a log tells you something was lost; it does not
tell you what, or why, or let you get it back. Rejected outright.

**Land everything and clean up downstream.** Schema on read. Rejected in ADR 0001, and the
benchmark shows what it actually buys at one million rows: 222,811 rows per second against
110,154, and all 16,000 defective rows landed as if they were fine.

**Quarantine and continue, with the whole batch held when the change is structural.**
Chosen.

## Decision

Two scopes, because the two failure kinds are different.

`scope='row'`: individual rows that fail a contract rule are written to the quarantine
table with the rule id that rejected them (`not_null:currency`, not "validation failed"),
the raw payload as JSON, the batch id and the contract version in force. The rest of the
batch lands. A rule id is what makes the queue triageable; a generic message is what makes
it ignorable.

`scope='batch'`: when the classifier decides a schema change is breaking under the
compatibility policy, nothing from that batch lands. All rows go to quarantine with the
change as the reason, and the contract is left alone. Landing half a batch under a schema
you have decided not to accept is worse than landing none of it.

Quarantine ids are `sha256(dataset | rule | payload_hash)`, deliberately excluding the
batch id. Upstream re-sending the same broken record tomorrow is the same defect, and a
queue that grows a fresh row for it every day is a queue nobody reads.

Replay is idempotent twice over: released rows are marked `replayed` so a second run finds
nothing, and the sink merges on the primary key so a duplicate replay could not create a
duplicate row anyway. A batch scoped hold is only released after the held batch is
re-classified against the current contract and comes back clean, which in practice means
somebody amended the contract for that specific column. An amendment to an unrelated column
releases nothing.

## Consequences

Positive:

- Reports stay current. One bad batch does not stop the other four feeds or the eight good
  batches around it.
- Every rejected row is recoverable and self describing. `schema-guard quarantine list`
  shows the rule, the payload and the batch it came from.
- The structural case still stops the line, so a currency switch cannot reach a dashboard
  by being 98 percent parseable.
- The fix path is a contract amendment plus a replay, both of which are commands rather
  than a data patching script.

Negative, and this is the real cost:

**Quarantine hides problems if nobody watches the queue.** That is not a hypothetical risk,
it is the predictable outcome. A pipeline that never fails looks healthy on every dashboard
that measures pipeline health, while a column of the source data silently stops arriving.
The tool has moved the failure from a place people notice (a red DAG) to a place they have
to choose to look. If the queue is unmonitored, this design is strictly worse than failing
fast, because it also feels fine.

Three mitigations are built in, and one is not:

1. `schema-guard ingest` exits with code 2 when a batch is blocked, so a scheduler treats a
   structural hold as a failed task by default. It takes a deliberate `|| true` to silence
   it.
2. Every quarantine write emits a WARNING level structured log line carrying the dataset,
   the rule and the count, so an alert can be built on log volume without any extra
   plumbing.
3. `schema-guard status` reports open quarantine depth per dataset in one line, and the
   ingest log table records rows quarantined per batch, so a trend is a single SQL query.

The mitigation that is deliberately not built in is an alerting integration. Alert routing
belongs to whatever the team already runs, and a half implemented alerter here would be
worse than none. The trigger to build one is the first week where open quarantine depth
grows without anyone opening a ticket, which is also the first honest metric to watch after
deploying this.

A second, smaller cost: a duplicated primary key within a batch is resolved as "first row
wins" and the losers are quarantined. That is a choice, not a truth. If a source genuinely
sends the same key twice with different values, this framework picks one and files the
other, and only the quarantine payload records what was discarded.
