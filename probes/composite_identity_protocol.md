# Held Composite Identity, Unadmitted V1

This is a prospective output-support primitive, not a renderer candidate yet.
It does not modify accepted V25 or its frozen grain-preservation audit.

The fixed model holds one drawing and the original screen-space grain residual
until the next original. The caller supplies independently correct backgrounds,
integer layer placements and unoccluded masks, and authenticates the complete
original roster before queries. One source fingerprint covers its complete
image, context, registration, identity, clock and optional opacity labels.

At genuine rationally coincident original timestamps, the whole output must
already equal that original bit for bit. Those observed pixels need no alpha
estimate, clean declaration or unclipped-grain condition. Promote only output
support, including foreground-covered pixels; never canonical support. Report
these additions separately from interpolation gains.

At other timestamps, the held drawing and integer placement must be identical
to the source's. Admit a screen pixel only if all three supplied background
float32 words match exactly and both source and query are unoccluded. Then the
clean query and held composite are the same native evaluation for any unchanged
P/alpha. With held screen residual I-H, Q+(I-H)=I. Copy the original stored bits
directly, including clipped/grain pixels. Equal fitted Q/H or numerically equal
means do not prove this condition. Changed artwork, fractional geometry,
different backgrounds and partial foreground coverage remain unsupported here.

The cancellation above is a real-arithmetic identity, not a universal guarantee
for a float64 subtract/add oracle on arbitrary float32 I/H. For example I=1e-30,
H=Q=64 loses I in that round trip. Copying I still preserves the observed source
bits. Actual source-generation and the unchanged native evaluator are separate
contracts; this helper does not certify their equality. Keep that adversarial
control and reject any nonzero native added error during the future full trial.

Only previously unsupported output can be changed. Accepted supported RGB and
support, pixels outside the fixed identity mask, and all canonical arrays remain
unchanged. No averaging, source selection, image warp, opacity/material prior,
residual addition or target/error-based eligibility occurs. Signed-zero B words
are deliberately distinct. Floor-held uniform clocks start at zero.

Next integration must reconstruct and guard accepted V25 float32 frames before
this stage, freeze all12 source contracts before query access, score all12 cases
and export current comparisons. Use a new prospective evaluator instead of
weakening the frozen clean-only V25 guard. Every newly supported clean or grain
pixel must have zero native float32 target error; original-anchor gains must
remain separate. Supplied context correctness is still an external assumption,
not automatic scene/layer decomposition or an artifact-free guarantee.
