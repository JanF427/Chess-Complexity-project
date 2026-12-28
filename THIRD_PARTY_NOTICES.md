# Licensing and attribution

Original code in Chess Complexity and Move-Error Risk is licensed under
AGPL-3.0-only; see LICENSE. This grant applies only to material the project's
copyright holders can license. It does not grant rights to datasets, trained
models, dependencies, or other third-party material under different terms.

The optional Maia integration uses **Maia-3**, developed by the University of
Toronto Computational Social Science Lab (CSSLab):

- Source: https://github.com/CSSLab/maia3
- Source revision: `1e13597c42d4858b7cfd7cfdae01e297263364b2`
- Source license: GNU Affero General Public License v3 (upstream LICENSE).
- Weights: https://huggingface.co/UofTCSSLab/Maia3-5M
- Weight revision: `b6559de2398d7140b985f28fd2c19fb5e47ddabe`
- SHA-256: `ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f`
- Paper: https://arxiv.org/abs/2605.19091

This integration does not modify upstream Maia source files or weights. It uses
an original Python adapter, the official tokenization/configuration and a frozen
policy head. The checkpoint key-name migration matches upstream's loader.
Versioned upstream file hashes are shipped in the package's `maia/upstream.json`.

The scored CSV importer reads previously exported move probabilities and
engine scores. It neither loads nor modifies upstream Maia code or weights.
The CSV lacks model revision and checksum information, so the adapter pins
above cannot establish which model produced those probabilities.

The official [5M model card at the pinned weight revision](https://huggingface.co/UofTCSSLab/Maia3-5M/blob/b6559de2398d7140b985f28fd2c19fb5e47ddabe/README.md)
states: "CC BY 4.0 (paper); see repo for code/weights license". It links to
CSSLab/maia3, whose LICENSE is AGPLv3, and explicitly lists research among the
model's intended uses. Accordingly, this integration treats the code and weights
as subject to upstream AGPLv3 terms. CC BY 4.0 refers to the paper, not the weights.
Our original-code license does not independently relicense upstream material.

Preserve upstream notices when conveying Maia and comply with the applicable
AGPL source-availability and modification-notice requirements. Modified versions
that support remote network interaction also have section 13 obligations.
Weights are kept local and excluded from this source-only distribution; any
future redistribution or hosted deployment needs review of those requirements.

Using Maia to compute research results does not, by itself, require the resulting
paper to be AGPL-licensed: section 2 governs whether program output itself is a
covered work. Cite the Chessformer paper when reporting use of Maia, as requested
upstream. Reusing upstream paper text or figures is a separate question under
that paper's license. These notices do not establish rights to our source datasets
or ownership of every contribution; those require their own publication review.

Python packages (including PyTorch, python-chess, LightGBM and scikit-learn) retain
their respective licenses. No source datasets, model weights, generated results
or externally owned artifacts are covered by the original-code license or
included in this source-only delivery.
