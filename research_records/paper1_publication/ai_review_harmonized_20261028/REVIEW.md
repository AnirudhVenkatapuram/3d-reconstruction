# Preliminary blinded AI visual review

**AI exploratory annotations; not human verification.** Labels A–F remain blinded and are shuffled independently for each panel. No method identities, keys, metrics or result tables were read for this review or merge.

All 80 panels were visually inspected: 364 available predictions rated and 116 unavailable entries explicitly unrated. Selected native GT/prediction pairs were inspected for 89 available rows; each row records whether this occurred.

[Read-only panel browser](index.html) · [AI JSON](ratings_ai.json) · [AI CSV](ratings_ai.csv) · [Completion and hashes](COMPLETION.json) · [Separate blank human review](../human_review_harmonized_20261028/index.html)

## Severity by capture and track

Severity: 0 = no clear failure; 1 = localized minor failure; 2 = conspicuous but coherent/usable; 3 = dominant severe corruption. Unavailable entries never receive severity 0.

| Capture / track | Available | Unavailable | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|---:|---:|
| t02 / heldout | 56 | 4 | 0 | 1 | 24 | 31 |
| t02 / reconstruction | 56 | 4 | 0 | 12 | 36 | 8 |
| t04 / heldout | 126 | 54 | 0 | 0 | 8 | 118 |
| t04 / reconstruction | 126 | 54 | 0 | 1 | 52 | 73 |

## Artifact flags and uncertainty

Counts below include available rated predictions only. A null flag is unknown/not assessable, not an absence. Each positive count uses its own assessable denominator; unavailable rows are excluded.

| Flag | Positive / assessable | Negative | Unknown |
|---|---:|---:|---:|
| blur | 341 / 364 | 23 | 0 |
| floaters | 198 / 364 | 166 | 0 |
| opacity | 169 / 361 | 192 | 3 |
| dynamic | 48 / 217 | 169 | 147 |
| specular | 24 / 73 | 49 | 291 |
| missingobject | 4 / 163 | 159 | 201 |

## Visual patterns recorded in the comments

The annotations repeatedly describe softened masonry, pavement, foliage and glass edges; angular streaks/shards or discrete intrusive blobs; and broad veils that obscure scene detail. Some views retain recognizable facade and curb geometry while fine texture is degraded. Lower-severity comments describe localized softness and edge distortion. Person, vehicle and reflection mismatches are recorded when visible; global corruption frequently makes those categories unknown. These are descriptions of the reviewed images, without causal attribution.

Examples below reproduce individual blinded row comments. Their code letters do not identify a method across panels.

- [t02_reconstruction_100_42_image_000030 / C](index.html#t02_reconstruction_100_42_image_000030), severity 1: Native pair closely preserves scene; minor softening of brick, bicycles and window edges.
- [t04_heldout_100_42_image_000007 / E](index.html#t04_heldout_100_42_image_000007), severity 2: Entrance and lawn remain coherent, but long foreground streaks and right-side fragments are conspicuous; reflected trees become streaks.
- [t04_heldout_100_42_image_000056 / F](index.html#t04_heldout_100_42_image_000056), severity 3: Road is covered by broad gray haze and glass reflections are streaked; the right-edge person is reduced to disconnected pale and green remnants. Person mismatch is visible, but no separate missing-object claim is made.
- [t04_heldout_100_42_image_000127 / D](index.html#t04_heldout_100_42_image_000127), severity 3: Lot is covered with shards and a large dark foreground blob; the single gray reference car becomes two separated red car-like forms. Reflections cannot be reliably assessed.

## Scope and integrity

Each panel was assigned to one AI review batch. The batches do not supply independent repeated ratings of the same items, so no interrater agreement is estimated. These counts describe this designated panel set and these AI judgments; they do not estimate human-rated prevalence or method-level performance. Codes remain blinded after this merge.

The merge validates the exact 480 template (panel, code) rows, 364 available / 116 unavailable entries, all 80 panel SHA-256 values, the source template SHA-256 and embedded summary/manifest SHA-256 values, reviewer provenance, severity ranges and flag types. It preserves comments, confidence and null uncertainty. It performs no automated visual classification or image-similarity scoring.

Source template SHA-256: `67b4ed00894d613d792d9386e2b16355404be1ce46c5e29f2fe452cb5ea664b2`  
Summary SHA-256: `034376f6a3cc6fc7c59ef65cb93d7d8ca4aca620da0437cc2e19d9dc6ddf6ee5`  
Manifest SHA-256: `b59f24a6d924f97ae5e9d848c6e5aa085a510eb5cba7ec4efb9cbe897323e507`

The original blank human JSON/CSV hashes are verified against INPUTS.json. Original human-package root files are read only and checked for changes during merging. Panel hashes appear in ratings_ai.json and COMPLETION.json; inspected native-pair hashes also appear in ratings_ai.json. The evidence status is `canonical_v2_ai_review`, reviewer_type is `ai`, and human_verified is false at both package and row level. This package cannot satisfy human-review readiness.

Rebuild and validate with `python3 merge_reviews.py`. An incomplete batch yields a pending status and no padded or invented merged rows.
