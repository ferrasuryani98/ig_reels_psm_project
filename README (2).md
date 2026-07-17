# Propensity Score Matching: Does Instagram's Reels Template Feature Boost Posting?

Instagram ships a **"Use Template"** feature for Reels: drop your own clips into the
timings and music cuts of an existing viral Reel. The product team wants to know if
using a template **causes** creators to post more Reels over the next 30 days.

The catch: nobody randomized template usage. Creators who opt in are exactly the
creators who post a lot anyway: prolific, trend-chasing accounts. Compare adopters
to non-adopters directly and you're measuring who they are, not what the feature did.

This notebook fixes that with **propensity score matching (PSM)** on simulated data
with a known injected effect, so the method can be checked against the truth.

## The approach

1. **Simulate 10k creators** with two confounders (prior posting frequency,
   trend-follower flag) that drive both template adoption and future posting.
   Inject a true treatment effect of exactly **+2.0 reels**.
2. **Fit a propensity model**: logistic regression predicting P(uses template)
   from the confounders.
3. **Match** each template user to the non-user with the nearest propensity
   score, with a caliper (0.2 sd) to discard bad matches. 1,906 matched pairs.
4. **Check balance**: confounder means must be near-identical after matching.
5. **Estimate the ATT**: difference in mean outcomes within the matched set.

## The result

| Estimate | Effect |
|---|---|
| True injected effect | **+2.00 reels** |
| Naive raw comparison | +4.20 reels |
| PSM estimate (ATT) | **+1.96 reels** |

Balance check: before matching, template users averaged 5.70 prior reels/month vs
3.63 for non-users, and 52% vs 30% trend-followers. After matching: 5.62 vs 5.63
and 51.5% vs 51.3%. Statistically twins.

**The takeaway:** the naive comparison overstates the feature's impact by more than
2x, crediting the template with activity those creators would have produced anyway.
PSM strips the selection bias and recovers the true effect within 0.04 reels.

## Caveats

- PSM only controls for **observed** confounders. An unmeasured one (creator
  ambition, say) would still bias the estimate.
- The estimate is an **ATT**, the effect on the kind of creator who adopts
  templates, not the average creator.
- The caliper discards treated creators without a comparable control, which
  narrows who the estimate describes.

## Run it

```
pip install numpy pandas scikit-learn
jupyter notebook reels_template_psm.ipynb
```
