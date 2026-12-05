# Master Execution Status

| Field | Value |
|---|---|
| Date | 2026-12-04 |
| Source | Generated from `CAPABILITY_MATRIX.csv`. Do not edit by hand; re-generate (AII-D-005) |
| Denominator | 95 atomic capabilities. **Proposed, not final** |
| Certified | 0 |
| In progress on `mvp-a` | 26 (branch-reported implemented with synthetic tests at `18c665e`; unmerged; not reviewed) |
| Proposed (not started, not authorised) | 69 |

## By group

| Group | Total | In progress (mvp-a) | Proposed |
|---|---|---|---|
| IO | 10 | 6 | 4 |
| QA | 10 | 5 | 5 |
| GE | 11 | 5 | 6 |
| CO | 11 | 6 | 5 |
| TX | 5 | 0 | 5 |
| ME | 1 | 0 | 1 |
| PR | 2 | 0 | 2 |
| HS | 2 | 0 | 2 |
| DS | 3 | 0 | 3 |
| CX | 4 | 3 | 1 |
| CORE | 7 | 1 | 6 |
| MD | 6 | 0 | 6 |
| OCR | 8 | 0 | 8 |
| DOC | 3 | 0 | 3 |
| DET | 2 | 0 | 2 |
| SEG | 2 | 0 | 2 |
| EMB | 2 | 0 | 2 |
| SIM | 3 | 0 | 3 |
| OPS | 3 | 0 | 3 |

## By wave

| Wave | Capabilities | Authorised |
|---|---|---|
| MVP-A | 25 | YES (AII-D-002) |
| W1 | 14 | no |
| W2 | 21 | no |
| W3 | 7 | no |
| W4 | 6 | no |
| W5 | 9 | no |
| W6 | 5 | no |
| W7 | 2 | no |
| W8 | 6 | no |

## Workstreams today

| Stream | Branch | State |
|---|---|---|
| MVP-A implementation | `mvp-a` (local, other agent) | in progress; MVP-A report written; open defects AII-DEF-001…006 |
| Research and architecture (CTO-AII-001) | `research/cto-aii-001` | complete; awaiting CTO architecture approval |

Note: CORE-05 is counted as in progress because mvp-a has a hygiene test (no network/framework imports) and the exception tree; its full scope (pickle scan, socket interception) is proposed.
