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

Preserve upstream notices when conveying Maia. The model card does not state a
separate weight-license grant; the project license does not relicense these
weights. Weights are kept local and excluded from distribution. Review the
upstream terms before distributing them or deploying a service that uses them.

Python packages (including PyTorch, python-chess, LightGBM and scikit-learn) retain
their respective licenses. No source datasets, model weights, generated results
or externally owned artifacts are covered by the original-code license or
included in this source-only delivery.
