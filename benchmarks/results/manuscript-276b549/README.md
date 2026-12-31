# Manuscript measurements for the v0.2.0 candidate

The Rust and binding archive records source revision `276b549` and a clean
working tree. The ITK archive is a fresh 3D run with matching input hashes.
The SciPy and MATLAB archive records their separately rerun, verified 3D
measurements. All measurements used the same M1, AC power and one worker.
`supplement-evidence.zip` contains supplementary raw visits, source drivers,
analysis, power readings and the paired UInt16 threshold follow-up.

The original resident-layout study had 18 cases; the supplement adds both
512² median cases. The original median comparison omitted the 1024² rolling
and pivot results; those are now measured. The supplement also verifies
.NET resident and plane-window connected-component calls against a full
reference. The Rust and binding binaries used for the latter are from the
same source revision; their hashes are recorded in the archive.

The matched threshold follow-up compared the older `092ab2d` shipping core
with `276b549`, using five alternating process pairs and complete output
verification. Median times were 7.088 and 7.242 ms; individual launch
medians overlapped. This did not reproduce the larger apparent difference
between separate benchmark campaigns.

Reproduction drivers, complete raw observations, warm-ups and correctness
records are included in the ZIP files. ITK's legacy erosion control is not
numerically equivalent and is excluded from the manuscript comparison.
