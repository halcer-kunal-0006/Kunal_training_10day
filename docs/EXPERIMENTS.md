# Experiments

All numbers come from `reports/` (`experiments.jsonl`, `comparison.md`, `final.json`).

## Task A: diagnosis of the Day 9 baseline

Train macro-F1 0.935, CV 0.807 ± 0.010, validation 0.837. The train–validation gap is
0.098, just under the 0.10 line I set for overfitting, so the automatic label is
"reasonable fit". I would not stop there: the learning curve is still rising
(val 0.825 → 0.837 from 80% to 100% of the data), so the model is **mildly variance-limited**
and regularization or more data should help.

Class level: `outage` is the weak queue (validation recall 0.61; 16 of 36 caught on test).
Largest confusions: feature_request → bug (15), billing → bug (12), billing → how_to (9).
Accuracy (0.864) hides the `outage` problem, which is why selection uses macro-F1 and every
table reports the weakest class.

## Task B/C: comparison (validation is the judge; test was untouched)

| Run | CV macro-F1 (Δ) | Val macro-F1 (Δ) | Weakest class (recall) | Verdict |
|---|---|---|---|---|
| baseline | 0.8069 ± 0.0100 | 0.8374 | outage (0.61) | — |
| min_df=1 / 3 / 5 | −0.0008 / 0.0000 / +0.0013 | 0.0000 / 0.0000 / −0.0014 | outage | no evidence |
| **ngram_range=1-1** | **0.8577 ± 0.0051 (+0.051)** | **0.8654 (+0.028)** | outage (0.74) | **helped** |
| ngram_range=1-3 | 0.7903 (−0.017) | 0.8288 (−0.009) | outage (0.58) | hurt |
| sublinear_tf=False | 0.8271 (+0.020) | 0.8543 (+0.017) | outage (0.63) | helped |
| use_categorical=False | 0.8066 (−0.000) | 0.8374 (0.000) | outage (0.58) | no evidence |
| C=0.1 / 0.3 | 0.471 / 0.633 | 0.476 / 0.705 | outage 0.00 / feature_request 0.28 | hurt |
| C=3 / 10 / 30 | 0.837 / 0.841 / 0.839 | 0.847 / 0.860 / 0.858 | outage 0.66 / 0.74 / fr 0.73 | helped |
| class_weight=balanced | 0.8429 (+0.036) | 0.8842 (+0.047) | billing (0.86) | helped |
| tune_scale_for=outage | 0.8163 (+0.009) | 0.8380 (+0.001) | feature_request (0.60) | no evidence |
| combined (4 factors) | 0.8290 (+0.022) | 0.8629 (+0.026) | billing (0.83) | helped, but see below |

Trade-offs (validation): `class_weight=balanced` raised accuracy +0.028 and hurt no class;
`ngram_range=1-1` gave up ~0.01 F1 on billing; the `outage` threshold shift lifted `outage`
but cost `feature_request` (−0.03 F1) and bought nothing overall.

## What I conclude, and what I do not

- **Supported:** removing bigrams, balanced class weights, weaker regularization and
  dropping sublinear TF each improved CV and validation beyond fold noise.
- **Not supported:** `min_df`, dropping channel/tier, and the threshold shift. No evidence either way.
- **Interactions:** the four-way combination (CV 0.829) is *worse* than unigrams alone (0.858).
  Improvements overlap or interact, so do not stack them blindly. I have not run pairs
  to find out which factors conflict; that is the next experiment.
- **Selection:** the rule (best CV among confirmed runs) chose unigrams. `class_weight=balanced`
  had the better validation F1 and fewer trade-offs; picking it after seeing the results would be
  changing the rule mid-experiment, so I report it rather than switch.

## Follow-up: unigrams + balanced weights (run after the test set was scored)

Run with `cli extra unigrams+balanced ngram_range=[1,1] class_weight=balanced`; train and validation only,
test untouched and `final.json` unchanged.

| | CV macro-F1 | Val macro-F1 | Val accuracy | Val outage recall / F1 |
|---|---|---|---|---|
| unigrams | 0.8577 ± 0.0051 | 0.8654 | 0.880 | 0.74 / 0.82 |
| balanced | 0.8429 ± 0.0076 | 0.8842 | 0.892 | 0.87 / 0.86 |
| **both** | 0.8296 ± 0.0193 | 0.8571 | 0.876 | 0.87 / 0.77 |

The pair is **worse than either part alone** on both CV and validation, and its CV is unstable
(folds 0.80 to 0.85, std 0.019 vs 0.005). Its `outage` recall matches balanced weights alone, but
the F1 is lower, which implies precision fell to about 0.69. Unigram features plus reweighting
over-predict `outage`. It still passes the "helped vs baseline" rule, which is why the rule alone
is not a reason to ship a combination. Two overlapping improvements do not add; I have not
investigated why beyond this. This does not change the selection or the test result, and I did not
score the pair on test.

## Task D: final, scored once on test (757 tickets)

| | macro-F1 | accuracy | outage recall | outage precision |
|---|---|---|---|---|
| baseline (refit on train+val) | 0.8202 | 0.8613 | 0.444 | 0.889 |
| unigrams | **0.8529** | **0.8758** | **0.639** | 0.852 |

+0.033 macro-F1. Costs: `access` precision 0.931 → 0.886, `feature_request` precision 0.973 → 0.941,
`how_to` recall 0.932 → 0.911. `outage` is still the weakest queue (23 of 36 caught).
The baseline's test score reproduces Day 9 exactly (0.8202), which confirms the setup is unchanged.
This is one measurement with no interval; the direction agrees with CV and validation, the size is not precise.

## Viva answers (draft, in my own words to check against)

1. **Recognizing overfitting:** training score well above validation/CV score, with a gap that persists
   as data grows; validation stops improving while training keeps improving.
2. **Why not tune on test:** each look leaks information. After many looks the test score is optimistically
   biased and no longer estimates unseen data. Here it is scored once, after the rule was fixed.
3. **What class weights change:** errors on rare classes cost more in the loss, so the decision boundary moves
   toward them: recall of rare classes rises, precision may fall, and probabilities are no longer calibrated.
4. **Lower accuracy but better?** Yes. With 31% `how_to`, a model that always says `how_to` has 31% accuracy
   and 0.08 macro-F1; more generally, a model that trades a little accuracy for finding rare, costly
   outages can be more useful. Accuracy hides per-class behaviour.
