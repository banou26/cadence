# Training-only alias-family validation, first frozen run

This is a separate validation overlay, not a replacement extractor, camera path,
renderer or material graph. All original transforms, selections, flags and
rejected alternatives remain unchanged. It uses only frozen correspondences and
matrices; it never reads or regenerates source images.

Families are formed from TRAINING correspondence identities and training model
errors only. Representatives use training fit and parameter-count parsimony.
The original reserved spatial test fold is used afterward, with eligibility
determined by the new training-derived footprint. Only the representative is
tested; other family members do not inherit its support.

## Rules and Limits

- At least8 shared training rows, overlap>=.8, prediction-difference p90<=.75
  analysis pixels and maximum<=1.5, with distributed shared points.
- Two models each supported by at least8 spatially distributed training rows
  that prefer it by more than the unchanged .25-pixel comparison margin are
  kept separate, even when their RANSAC inlier sets overlap.
- Deterministic complete-link families do not merge incompatible endpoints of
  an alias chain. Compatible relations crossing the chosen partition remain
  recorded; no transitive closure is called a physical layer.
- Nearer true motions may be indistinguishable under these fixed gates.
  Multi-model support is explicitly an unresolved parameter family, never a
  unique motion certificate. Equal motion with disjoint supplied training
  correspondence associations does not merge.
- Frozen motion_discovery does not export independent material-owned training
  associations. Its adapter reconstructs geometric training inliers only.
  These are compatibility sets, not proof that points belong to one object.
- The original discovery sometimes serialized fewer models than its candidate
  pool contained. Those missing rivals cannot be silently discarded: the new
  overlay refuses support certification for the entire incomplete-pool pair.

## Outcomes

All six HD overlays and the real-battle39->40 study were written and hashed
before any fixture-label evaluation file was read. There are1086 HD pair rows.
The2777 complete-pool singleton validation checks exactly reproduce the old
rule. This isolates the changes caused by excluding same-family rivals.

Only two formerly rejected representatives newly pass:

| Frozen case | Pair | Representative | Post-freeze evidence |
| --- | --- | --- | --- |
| 640 clean |14->18|H3 from family{H2,H3}|13 target-center witnesses; model error1.380 native px; measured witness p90error2.651px|
| Native bandwidth clean |15->16|H1 from family{H1,H3}|141 background-center witnesses; model error0.0225px; measured witness p90error0.7307px|

The second family shares69 training rows, with prediction-difference p90.680px.
Its chosen translation has69 training and64 heldout supporters after rival
accounting. Both original member flags remain false. The former gain's1.38px
model error is not pixel-perfect motion merely because it passes the3px gate.

Neither new representative contradicts another center-labeled region with at
least8 witnesses in the fixed diagnostic. This is a bounded absence of detected
new contradictions, not proof of whole-object ownership or artifact freedom.

The real-battle39->40 alternatives differ by p90.786 analysis pixels, exceeding
the fixed.75 threshold. They remain separate and the original rejection is not
repaired. No threshold was retuned for that example.

## Comparable Denominators

Original and overlay support are compared only on complete original pools:

| Case | Complete /181 pairs | Background original->overlay | Target original->overlay | Occluder original->overlay |
| --- | ---: | ---: | ---: | ---: |
| 640 clean |169|169->169|102->103|163->163|
| 640 grain |173|170->170|106->106|166->166|
| Native clean |160|160->160|125->125|48->48|
| Native grain |150|150->150|115->115|148->148|
| Native bandwidth clean |172|171->172|107->107|96->96|
| Native bandwidth grain |176|176->176|108->108|147->147|

The lower all-pair overlay totals in report.json mostly reflect explicit missing
competitor information, not lost source evidence. No old/new validation hybrid
is used as a rendered or integrated result.

This first run's13 core tests and one probe test passed, including train/holdout
invariance, disjoint support, close true motions, incomplete pools and parameter
class checks. Independent review subsequently found two API guard issues:
nonempty flattened coordinate arrays were accepted by reshaping, and accepted
NumPy-float config values were not normalized for JSON. Valid frozen inputs and
default settings do not exercise either issue. They are being fixed in a new
revision; this artifact and its producer copies remain unchanged.
