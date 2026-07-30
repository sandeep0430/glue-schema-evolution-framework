"""schema_guard: contract driven ingestion with schema change classification.

The package is deliberately split so each piece can be tested on its own:

``contracts``    versioned dataset contracts on disk, plus the compatibility policy
``types``        the small logical type lattice used to compare fields
``classifier``   turns (previous contract, incoming batch) into typed change records
``drift``        population stability index and two sample KS test for semantic drift
``validate``     row level rule evaluation producing clean and quarantined frames
``quarantine``   quarantine store with idempotent replay
``transforms``   pure transform functions behind an AWS Glue shaped adapter
``ddl``          Snowflake DDL emission via sqlglot
``sink``         DuckDB landing zone modelling a Snowflake landing schema
``pipeline``     the orchestration that wires the above together
"""

__version__ = "0.1.0"
