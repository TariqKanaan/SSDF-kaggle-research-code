# B1-V3 Final Evaluation Report

- Integrity: **PASS**
- Independent test seeds: **96**
- Primary variable-session condition: `random_balanced:13,20,30,50`
- Selected PH parameters: `{'candidate': 'ph_d002_t5', 'delta': 0.02, 'threshold': 5.0, 'beta': 0.05, 'warmup': 5, 'min_block': 5, 'development_mean_J_random': 0.4709375, 'development_mean_clean_PFA_random': 0.060625, 'development_mean_FFRclean_random': 0.0016937500000000002, 'guardrail_pass': True, 'selection_note': 'Selected the highest-development-J PH candidate among candidates passing clean PFA and FFR guardrails.'}`
- Development-selected fixed K: **50**
- PH clean guardrails pass: **True**
- Comparison baseline clean guardrails pass: **True**

## Primary paired J_attack contrasts

| SNR | Contrast | Mean difference | 95% CI | Wins/Losses/Ties | Raw p | Holm p | Supported improvement |
|---:|---|---:|---:|---:|---:|---:|---|
| -9 | XS-PH - XS-fixed20 | 0.01068 | [-0.01036, 0.03073] | 41/36/19 | 0.31555 | 0.88634 | False |
| -9 | XS-PH - XS-fixed50 | 0.01943 | [-0.00224, 0.04073] | 41/33/22 | 0.078019 | 0.31208 | False |
| -6 | XS-PH - XS-fixed20 | -0.00469 | [-0.02094, 0.01104] | 41/39/16 | 0.58546 | 0.88634 | False |
| -6 | XS-PH - XS-fixed50 | 0.01005 | [-0.00833, 0.02844] | 41/31/24 | 0.29545 | 0.88634 | False |

## Clean operating guardrails

| Pipeline | SNR | Achieved clean PFA | FFRclean | PFA pass | FFR pass |
|---|---:|---:|---:|---|---|
| XS-PH | -9 | 0.02417 | 0.00333 | True | True |
| XS-PH | -6 | 0.02417 | 0.00333 | True | True |
| XS-fixed20 | -9 | 0.02573 | 0.00326 | True | True |
| XS-fixed20 | -6 | 0.02573 | 0.00326 | True | True |
| XS-fixed50 | -9 | 0.02484 | 0.00312 | True | True |
| XS-fixed50 | -6 | 0.02484 | 0.00312 | True | True |

## Interpretation

The predeclared criteria for claiming a PH sensing-performance improvement were NOT met. Report the observed estimates and uncertainty; do not claim an incremental sensing-performance benefit. Boundary-detection performance is a separate result.

Thresholds were calibrated on independent clean-H0 data at a nominal 0.05 PFA target. Achieved clean PFA is measured on final test seeds and is not forced to equal 0.05.

Final-test results must not be used to retune PH parameters or choose K. Any changes after inspection require a new independent test-seed pool.
