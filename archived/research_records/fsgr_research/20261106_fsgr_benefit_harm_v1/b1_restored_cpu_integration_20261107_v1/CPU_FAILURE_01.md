# Preserved initial synthetic fixture failure

The first CUDA-hidden CPU harness run failed with `RuntimeError: unexpected ADC
callback`. The synthetic model invoked gsplat `step_post_backward` positionally,
but the candidate observer explicitly accepts the keyword-only calling pattern
used by the actual pinned SplatfactoModel. Initial fixture SHA-256:
`11d23156abc22a0bd33e1303799701a98df7d0a9eee52cf31c554e5dde804aae`.
The test fixture is corrected to use the observed actual model call signature;
this is not evidence of GPU correctness. No job or real data were used.
