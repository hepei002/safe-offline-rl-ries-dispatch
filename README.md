# Storage command realizability — software and aggregate results

Version `jes-source-v1.0.0`. This release concerns usable electric/thermal
inventory, clipped energy reports and conditional predictive correction. It
replaces neither the underlying data providers' licences nor their access
conditions. It contains no manuscript, submission documents, article figures,
reviewer correspondence or credentials.

This is a **software/aggregate-results release, not the full frozen evidence
archive**. Upstream hourly inputs, offline transitions, trained weights,
per-step dispatch/solver traces and the numerical NPZ regression fixture are
not redistributed while their downstream sharing terms are being clarified.
`WITHHELD_INVENTORY.csv` records exact hashes and reasons for withheld frozen
files; it does not grant access to them. Do not report the complete evidence
bundle or saved-model replay as publicly available on the strength of this tag.

## Scientific scope

The full local study evaluated 12,672 controlled episodes, 2,160 matched states,
768 initial sensitivity problems, 320 historical-forecast episodes and 1,680
frozen-model transfer episodes. Development replay covered 72 models and 2,592
episodes. Those are repeated simulated conditions, not independent field sites.
The Robin clock views are two interpretations of one building cluster.

The old positive support-gate claim is withdrawn. Economic MPC was cheaper
than preserving learned proposals in the main comparisons. More training did
not establish adequate policies or convergence. Historical forecasts exposed
uncertainty-box undercoverage and heat shortfalls. Conditional aggregate-model
results are not AC/hydraulic/unit-commitment, field or infinite-horizon safety.
The carried allowance is not realized regret against MPC. Restricted LP/cache
correction is not uniformly near-lossless or a measured runtime speedup.

## Contents and provenance

- `src/`, `scripts/`, `tests/`, `configs/`: source/configuration bytes from the
  frozen local evidence candidate, with per-file hashes.
- `analysis/`: explicitly selected aggregate numerical tables, not hourly data.
- `licenses/`: upstream notices and metadata, not blanket project-MIT grants.
- `release_assets/jes_external_inputs_v1.json`: pinned extra OPSD runtime input.
- `PUBLIC_SOURCE_MANIFEST.json`: supplied file hashes and boundaries.
- `WITHHELD_INVENTORY.csv`: missing frozen-artifact hashes and access limitations.

All numerical tables retain their recorded values. Scripts may contain legacy
modules required by frozen imports; presence does not validate old claims.
Old releases `Tag1`/`Tag2` and DOI `10.5281/zenodo.21381039` identify the earlier
study, not this version. This release is published on a separate source branch
without replacing the legacy default-branch history.

## Runtime and verification

The observed research runtime is Windows/Python 3.10.9 CPU; exact package pins
are in `requirements-research-tested.txt`. No fresh-OS, fresh-pip, Linux or
bitwise-identical retraining demonstration is claimed. Source paths in frozen
records can contain Windows separators.

The complete 293-test suite passed locally after restoring the exact external
German inputs and numerical fixture. That is **not** a claim that this public
source-only release passes all tests without those withheld dependencies.
Do not delete failing data-dependent tests or reinterpret skipped tests as
successful full reproduction. Run data-free modules first, for example:

```text
python -m unittest tests.test_storage_realizability tests.test_storage_interval_maximality
```

Full-suite entry point: `python scripts/run_rebuild_test_suite.py`, after
providing all required inputs/fixture. Per-study saved-artifact auditors also
require the withheld evidence, not just the aggregate tables. Bibliography
auditors referencing an unpublished paper are not public reproduction entry
points; the paper is intentionally absent.

## Upstream inputs

Acquire the exact versions from the original providers under their terms:

- OPSD Time Series 2020-10-06:
  <https://doi.org/10.25832/time_series/2020-10-06>.
- OPSD Weather Data 2020-09-16:
  <https://doi.org/10.25832/weather_data/2020-09-16>.
- When2Heat 2023-07-27:
  <https://doi.org/10.25832/when2heat/2023-07-27>.
- Building Data Genome 2, commit
  `9b97ccbe90096aff42ed4fd6493bf7ae692d7118`:
  <https://github.com/buds-lab/building-data-genome-project-2>;
  descriptor <https://doi.org/10.1038/s41597-020-00712-x>.

`python scripts/verify_jes_external_inputs.py` is check-only; add `--download`
or `--from-directory DATASET_ROOT` explicitly to obtain the pinned OPSD
renewable table. It does not obtain all data needed for full reconstruction.
The German joined table also needs Weather/When2Heat; acquisition is not a
licence grant. `scripts/download_bdg2_candidate.py` acquires pinned upstream
files and retains licence bytes. Review source terms before using either route.

German heat profiles are model-based scaled profiles, not park measurements;
three isolated missing UTC hours were interpolated in the joined German data.
The selected Robin meter series are not imputed. Device equipment and tariff
are modeled, not surveyed or observed market/field installations.

## Licences and access limitations

Root MIT `LICENSE` covers project software, not all files. Aggregate numerical
outputs under `analysis/` are offered under `RESULTS_LICENSE.md`; third-party
notices retain their own terms. No licence is granted here for withheld data,
models or traces. ENTSO-E's free-reuse list must not be extended to unlisted
actual-load/generation data. Renewables.ninja's general data terms include a
noncommercial condition; no broader grant is inferred for the specific OPSD
weather package. The BDG2 supplied licence text, including its unusual heading,
is retained verbatim and not silently relabeled MIT or assigned a guessed SPDX
version. When2Heat data are CC BY 4.0, distinct from its software licence.

Authors: Pei He, Kai Li, Xiaodong Wang, Yangming Guo. No specific research grant
is declared. AI-assisted planning, text, code and analysis development is
disclosed in the article; exact historical tool/model versions could not be
verified. Neither author confirmation nor this release guarantees novelty,
adequately trained control, legal clearance for every upstream asset, or
journal acceptance.
