# Paired diffuse-footprint replication

Continuation-order replication only. t02 seed42 was discovery; t04 is independent. Native subset controls are not a novel architecture. No speed, compression, or significance claim.

| Scene | Seed | Branch | Validation DreamSim | Test DreamSim | Active parameters |
|---|---:|---|---:|---:|---:|
| t02 | 42 | full_native_reference | 0.0623639 | 0.0514218 | 179559361 |
| t02 | 42 | anchored_reference | 0.0616927 | 0.0493137 | 170429224 |
| t02 | 42 | native_7_warm | 0.0614743 | 0.0487256 | 21303653 |
| t02 | 17 | full_native_reference | 0.0634755 | 0.0506976 | 179559361 |
| t02 | 17 | anchored_reference | 0.0623200 | 0.0486156 | 170429224 |
| t02 | 17 | native_7_warm | 0.0627264 | 0.0482235 | 21303653 |
| t02 | 43 | full_native_reference | 0.0630960 | 0.0509479 | 179559361 |
| t02 | 43 | anchored_reference | 0.0630358 | 0.0475950 | 170429224 |
| t02 | 43 | native_7_warm | 0.0621123 | 0.0473427 | 21303653 |
| t04 | 42 | full_native_reference | 0.2153627 | 0.2110187 | 75094551 |
| t04 | 42 | anchored_reference | 0.2128489 | 0.2081395 | 71276184 |
| t04 | 42 | native_7_warm | 0.2116849 | 0.2079861 | 8909523 |
| t04 | 17 | full_native_reference | 0.2123950 | 0.2112454 | 75094551 |
| t04 | 17 | anchored_reference | 0.2128671 | 0.2084907 | 71276184 |
| t04 | 17 | native_7_warm | 0.2105797 | 0.2081476 | 8909523 |
| t04 | 43 | full_native_reference | 0.2155845 | 0.2119170 | 75094551 |
| t04 | 43 | anchored_reference | 0.2126222 | 0.2087426 | 71276184 |
| t04 | 43 | native_7_warm | 0.2124994 | 0.2088109 | 8909523 |

Integrity complete: True
Qualified for efficient-head development under unchanged quality gates: False

{
  "t02": {
    "validation_means": {
      "full_native_reference": 0.06297847429911295,
      "anchored_reference": 0.06234950621922811,
      "native_7_warm": 0.06210432449976603
    },
    "frozen_base": 0.07776470184326172,
    "strongest_reference": "anchored_reference",
    "candidate_relative_difference": -0.00393237628217924,
    "improvement_retained": 1.0159051967579198,
    "paired_seed_differences": [
      {
        "seed": 42,
        "candidate_minus_full_native": -0.0008895397186279297,
        "candidate_minus_anchored": -0.0002183437347412151
      },
      {
        "seed": 17,
        "candidate_minus_full_native": -0.0007491469383239663,
        "candidate_minus_anchored": 0.00040632486343384483
      },
      {
        "seed": 43,
        "candidate_minus_full_native": -0.00098376274108887,
        "candidate_minus_anchored": -0.0009235262870788546
      }
    ],
    "mean_per_view_candidate_minus_reference": {
      "image_000086": -0.00010397036870320638,
      "image_000087": -0.0004153251647949219,
      "image_000088": -0.0035647153854370117,
      "image_000089": -0.0005181829134623209,
      "image_000090": 0.0033762852350870767
    },
    "leave_one_view_out_mean_differences": {
      "image_000086": -0.00028048455715179443,
      "image_000087": -0.0002026458581288656,
      "image_000088": 0.0005847016970316569,
      "image_000089": -0.00017693142096201583,
      "image_000090": -0.0011505484580993652
    },
    "checks": {
      "mean_within_strongest_reference_1pct": true,
      "mean_retains_95pct_improvement": true,
      "seed42_80pct_views_improve": true,
      "seed42_no_large_regression": true,
      "seed17_80pct_views_improve": false,
      "seed17_no_large_regression": true,
      "seed43_80pct_views_improve": false,
      "seed43_no_large_regression": false
    },
    "qualified": false
  },
  "t04": {
    "validation_means": {
      "full_native_reference": 0.21444740692774455,
      "anchored_reference": 0.21277941200468276,
      "native_7_warm": 0.21158801317214965
    },
    "frozen_base": 0.2165709416071574,
    "strongest_reference": "anchored_reference",
    "candidate_relative_difference": -0.0055992204382390165,
    "improvement_retained": 1.3142264356199436,
    "paired_seed_differences": [
      {
        "seed": 42,
        "candidate_minus_full_native": -0.0036777814229329298,
        "candidate_minus_anchored": -0.0011639952659606712
      },
      {
        "seed": 17,
        "candidate_minus_full_native": -0.0018153031667073605,
        "candidate_minus_anchored": -0.002287399768829357
      },
      {
        "seed": 43,
        "candidate_minus_full_native": -0.0030850966771443777,
        "candidate_minus_anchored": -0.00012280146280926885
      }
    ],
    "mean_per_view_candidate_minus_reference": {
      "image_000256": 0.006499667962392171,
      "image_000257": -0.006176312764485677,
      "image_000258": -0.005682051181793213,
      "image_000259": 0.0022936264673868814,
      "image_000260": 0.007227619489034017,
      "image_000261": 0.0005105535189310709,
      "image_000262": 0.005858182907104492,
      "image_000263": -0.0048517584800720215,
      "image_000264": -0.002609809239705404,
      "image_000265": -0.00017964839935302734,
      "image_000266": 0.000961462656656901,
      "image_000267": -0.021477580070495605,
      "image_000268": -0.0015658140182495117,
      "image_000269": 0.004837910334269206,
      "image_000270": -0.0035170316696166992
    },
    "leave_one_view_out_mean_differences": {
      "image_000256": -0.0017407607464563278,
      "image_000257": -0.0008353335516793388,
      "image_000258": -0.0008706379504430862,
      "image_000259": -0.0014403292110988072,
      "image_000260": -0.0017927572840736026,
      "image_000261": -0.001312966857637678,
      "image_000262": -0.001694940385364351,
      "image_000263": -0.0009299445719945998,
      "image_000264": -0.0010900838034493582,
      "image_000265": -0.001263666720617385,
      "image_000266": -0.0013451746531895228,
      "image_000267": 0.0002576141130356561,
      "image_000268": -0.0011646548906962078,
      "image_000269": -0.0016220637730189732,
      "image_000270": -0.0010252822013128372
    },
    "checks": {
      "mean_within_strongest_reference_1pct": true,
      "mean_retains_95pct_improvement": true,
      "seed42_80pct_views_improve": true,
      "seed42_no_large_regression": true,
      "seed17_80pct_views_improve": true,
      "seed17_no_large_regression": true,
      "seed43_80pct_views_improve": true,
      "seed43_no_large_regression": true
    },
    "qualified": true
  }
}

```text
JobID|JobName|State|ExitCode
21602221|rep_t04_baseline|COMPLETED|0:0
21602222|rep_t02_s17_full_native_reference|COMPLETED|0:0
21602223|rep_t02_s17_anchored_reference|COMPLETED|0:0
21602224|rep_t02_s17_native_7_warm|COMPLETED|0:0
21602225|rep_t02_s43_full_native_reference|COMPLETED|0:0
21602226|rep_t02_s43_anchored_reference|COMPLETED|0:0
21602227|rep_t02_s43_native_7_warm|COMPLETED|0:0
21602228|rep_t04_s42_full_native_reference|COMPLETED|0:0
21602229|rep_t04_s42_anchored_reference|COMPLETED|0:0
21602230|rep_t04_s42_native_7_warm|COMPLETED|0:0
21602231|rep_t04_s17_full_native_reference|COMPLETED|0:0
21602232|rep_t04_s17_anchored_reference|COMPLETED|0:0
21602233|rep_t04_s17_native_7_warm|COMPLETED|0:0
21602234|rep_t04_s43_full_native_reference|COMPLETED|0:0
21602235|rep_t04_s43_anchored_reference|COMPLETED|0:0
21602236|rep_t04_s43_native_7_warm|COMPLETED|0:0
```
