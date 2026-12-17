| Run | Change | CV macro-F1 | Val macro-F1 | Val acc Δ | Weakest class (recall) | Worst F1 drop | Verdict |
|---|---|---|---|---|---|---|---|
| baseline | — | 0.8069 ± 0.0100 (+0.0000) | 0.8374 (+0.0000) | +0.0000 | outage (0.61) | none | baseline |
| min_df=1 | min_df=1 | 0.8061 ± 0.0102 (-0.0008) | 0.8374 (+0.0000) | +0.0000 | outage (0.61) | none | no evidence of improvement |
| min_df=3 | min_df=3 | 0.8069 ± 0.0100 (+0.0000) | 0.8374 (+0.0000) | +0.0000 | outage (0.61) | none | no evidence of improvement |
| min_df=5 | min_df=5 | 0.8082 ± 0.0100 (+0.0013) | 0.8360 (-0.0014) | -0.0013 | outage (0.61) | feature_request -0.01 | no evidence of improvement |
| ngram_range=1-1 | ngram_range=[1, 1] | 0.8577 ± 0.0051 (+0.0508) | 0.8654 (+0.0280) | +0.0159 | outage (0.74) | billing -0.01 | helped |
| ngram_range=1-3 | ngram_range=[1, 3] | 0.7903 ± 0.0127 (-0.0166) | 0.8288 (-0.0086) | -0.0039 | outage (0.58) | outage -0.02 | hurt |
| sublinear_tf=false | sublinear_tf=False | 0.8271 ± 0.0076 (+0.0202) | 0.8543 (+0.0169) | +0.0132 | outage (0.63) | none | helped |
| use_categorical=false | use_categorical=False | 0.8066 ± 0.0169 (-0.0003) | 0.8374 (+0.0000) | +0.0040 | outage (0.58) | outage -0.02 | no evidence of improvement |
| C=0p1 | C=0.1 | 0.4714 ± 0.0132 (-0.3355) | 0.4757 (-0.3617) | -0.1677 | outage (0.00) | outage -0.75 | hurt |
| C=0p3 | C=0.3 | 0.6330 ± 0.0098 (-0.1739) | 0.7051 (-0.1323) | -0.0647 | feature_request (0.28) | feature_request -0.33 | hurt |
| C=3p0 | C=3.0 | 0.8368 ± 0.0075 (+0.0299) | 0.8470 (+0.0096) | +0.0027 | outage (0.66) | bug -0.01 | helped |
| C=10p0 | C=10.0 | 0.8410 ± 0.0067 (+0.0341) | 0.8604 (+0.0230) | +0.0093 | outage (0.74) | bug -0.00 | helped |
| C=30p0 | C=30.0 | 0.8388 ± 0.0045 (+0.0319) | 0.8575 (+0.0201) | +0.0066 | feature_request (0.73) | bug -0.01 | helped |
| class_weight=balanced | class_weight=balanced | 0.8429 ± 0.0076 (+0.0360) | 0.8842 (+0.0468) | +0.0278 | billing (0.86) | none | helped |
| tune_scale_for=outage | tune_scale_for=outage | 0.8163 ± 0.0103 (+0.0094) | 0.8380 (+0.0006) | -0.0013 | feature_request (0.60) | feature_request -0.03 | no evidence of improvement |
| combined | C=10.0, class_weight=balanced, ngram_range=[1, 1], sublinear_tf=False (multi-factor) | 0.8290 ± 0.0116 (+0.0221) | 0.8629 (+0.0255) | +0.0132 | billing (0.83) | access -0.01 | helped |
| unigrams+balanced | class_weight=balanced, ngram_range=[1, 1] (multi-factor) | 0.8296 ± 0.0193 (+0.0227) | 0.8571 (+0.0197) | +0.0119 | billing (0.82) | access -0.02 | helped |
