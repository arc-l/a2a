# A2A-Policy: LIBERO simulation checkpoint

[Download from the Rutgers Box `model/` folder](https://rutgers.app.box.com/s/inc77v41aehwfdyp6utwmxpmhrwo1j2p/folder/435640657467).

The folder includes `SHA256SUMS` and `verify-downloads.ps1` for verifying all
model files. Run verification from the downloaded model folder.

This release contains one **LIBERO-Object** policy checkpoint (observation mode
`masked_tokens`). It is a simulation checkpoint: it is not the real-robot (Piper)
policy and is not packaged to reproduce the policy experiments in the paper.

| File | Purpose |
|---|---|
| `a2a_policy_libero_masked_tokens.pt` | Policy weights and export metadata; 223,367,181 bytes |
| `policy_args.json` | Architecture and policy configuration |
| `action_normalizer.json` | Action normalization values |
| `model_manifest.json` | Checkpoint variant and export metadata |
| `A2A-GroundingModel.pt` | Matching online grounding checkpoint |

The checkpoint contains the policy weights and the action normalizer; optimizer
state is removed. It does not establish real-robot deployability, real-time
operation, or autonomous success detection.

SHA256 for `a2a_policy_libero_masked_tokens.pt`:

```text
f1cb5a37fa998a0cdeff5f66d927617da8e8c4c3be103fda18958fe3c4114d78
```

The policy also requires frozen DINOv2/MiniLM backbones and online grounding with
A2A-GroundingModel.
The complete policy training/inference integration and these external backbones
are not bundled in this release. See [A2A-GroundingModel](../A2A-GroundingModel)
and `MODELS_README.txt` for checkpoint compatibility notes.

Validation/test annotations and the real-robot policy remain pending. Upstream
models and datasets retain their original terms.
