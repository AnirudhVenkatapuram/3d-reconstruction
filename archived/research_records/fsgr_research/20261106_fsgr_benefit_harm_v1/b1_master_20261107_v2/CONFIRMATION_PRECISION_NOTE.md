# Confirmation precision planning note

No outcomes were used. For the existing six-scene, five-contrast family, the
planned Bonferroni 99% two-sided t interval uses df=5 and critical value
4.03214298. Its half-width is approximately 1.6461 times the sample standard
deviation of the six paired scene-level contrast values.

For an estimated contrast of exactly 0.005 to have an interval strictly exclude
zero under this calculation, its observed scene-level standard deviation would
need to be less than approximately 0.00304. This is arithmetic, not a power
analysis or a prediction of observed variability. The 0.005 engineering margin
is not a human perception threshold. Reversal requires separately supported
benefit and harm; a condition interaction alone does not suffice. Do not add
scenes/seeds or alter thresholds after inspecting outcomes to rescue a claim.

The draft analysis implementation and fabricated-data tests are
`confirmation_contrasts.py` and `test_confirmation_contrasts.py` in this
directory. They calculate the prescribed contrasts and intervals but do not
make a claim decision or analyze failures and secondary endpoints. The code is
not frozen and no scientific outcomes have been processed.
