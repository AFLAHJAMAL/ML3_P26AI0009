# Q2 fairness criterion and predictions
(Write your own version of the numbers if you disagree with mine. COMMIT THIS FILE BEFORE RUNNING q2_ab.py / q2_c.py
so the git history shows the predictions were made before the results.)

## Q2(a) fairness criterion (same one used in Q1(a))
- Parameter counts within about 2% of each other: MLP [136,136] (437,930) vs SmallCNN (429,386).
- Same data, optimiser (Adam), batch size, epochs (30), seed, no augmentation.
- Learning rate chosen separately for each model on the VALIDATION set; best validation epoch kept.
- Test set used only once at the end.
Proposed reason for the gap: the CNN uses LOCAL neighbourhoods with SHARED weights, so it can detect
edges / textures wherever they occur; the MLP has no notion of which pixels are neighbours.

## Q2(b) prediction (pixel positions shuffled with one fixed permutation, same for train/val/test)
- MLP: test accuracy about the same as clean (within about 1.5 points), because a shuffle only re-labels its input weights.
- CNN: large drop, at least 15 points, to roughly the MLP level or below (below 60%), because neighbouring pixels are no longer related.
- So the CNN advantage should mostly disappear. If it does, that supports "locality / weight sharing" as the reason in (a).

## Q2(c) hypotheses, decision rule and predictions
- H_shape : the CNN's advantage comes from fine local shape/texture.
- H_colour: the CNN's advantage comes from colour / coarse layout.
- gray = colour removed, fine detail kept.  blur = colour kept, detail removed (4x4 resolution).
- Gap = CNN test acc - MLP test acc, per condition.
- Decision rule: if the gap in gray is at least 70% of the clean gap AND the gap in blur is below 30% of the clean gap -> H_shape.
  If the gap in blur stays at least 70% of the clean gap and gray loses more than half of it -> H_colour. Otherwise: mixed / inconclusive.
- Predictions: CNN gray drops only a few points (about 3-8). CNN blur drops a lot (to about 35-45%).
  MLP loses a bit more from gray than the CNN does and holds up better on blur than the CNN, so the gap shrinks a lot on blur.
- Expected confidence: on blur the CNN should be less confident overall, and wrong predictions should still sometimes be confident.
