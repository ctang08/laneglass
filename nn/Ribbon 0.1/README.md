# Ribbon 0.1

This offline experiment predicts three complete paths in the front camera. At a fork the paths can diverge. One softmax score applies to each whole path, so the displayed route follows the highest-scoring candidate through all 15 stations. The candidate numbers have no assigned driving semantics.

## Model

- **Camera.** Decode the current raw video frame, resize the entire field of view to 192 × 108 RGB, then extract 7 × 12 spatial CNN tokens with learned positions.
- **Map.** [RoadGraph](../ribbon_net.py) encodes the planned segments and junction arms, including the chosen exit. Add the mean direction to each station and its inverse index. The 15 queries run from 5 to 75 m in 5 m steps.
- **Fusion.** Four-head cross-attention lets each map query read the camera tokens. Both encoders and the decoder train from scratch. There is no BEV warp, camera calibration input, temporal state or motion encoder.
- **Output.** Each candidate predicts a center and spread along both pixel axes at each station. The two one-dimensional softmaxes multiply to the exact spatial softmax of additive row and column logits. The three distributions are mixed with the whole-path softmax. Pixel axes are independent within each candidate at a station. The model can put mass in several places but cannot model arbitrary shapes within one component.

For candidate `k`, training adds the log probability of every valid target pixel along the path to the log probability of choosing `k`. It then applies log-sum-exp across candidates once per frame. The negative sum over frames is divided by the number of scored pixels. This encourages consistent path choices. It does not guarantee distinct branches or calibrated confidence.

## Run from the repository root

Use the [neural setup](../README.md#train-and-compare), including local routing dependencies, the matching YOLOP vehicle-mask caches and FFmpeg. Choose a new output directory. The experiment leaves drive folders, original labels and the live model unchanged.

```sh
experiment='nn/Ribbon 0.1'
run=captures/predictions/ribbon_01/new_run
.venv/bin/python -m unittest discover -s "$experiment"
.venv/bin/python "$experiment/train.py" --output "$run" --epochs 20 --seed 42
.venv/bin/python "$experiment/evaluate.py" "$run"
# Only after the checkpoint is frozen
.venv/bin/python "$experiment/evaluate.py" "$run" --test
.venv/bin/python "$experiment/preview.py" "$run"
```

Training reserves the unique `_validation` and `_test` folders, checks for duplicate drive IDs and considers every other phone recording. A recorded route log takes precedence over legacy plans. Recordings without a plan are skipped. Retrospective plans are flagged in `coverage.json`. The existing [sample builder](../prepare_drive.py) replays route changes, matches and reviewed exclusions every run. Every twelfth video frame is eligible.

The reconstructed driven trace supplies weak supervision only where `route_target_valid` permits it. The shared camera projection uses the saved offline pose when available, otherwise the frame camera estimate. Targets must be more than 1 m in front of the camera, in frame and outside cached vehicle masks. Those masks also hide overlays in replay. They do not establish actual visibility. The hood, grades, occlusion and lens errors can still affect these labels.

Training saves `model.pt` at the lowest 5–45 m mean validation error and logs each epoch in `training.json`. Evaluation writes a new `validation/` or `test/` folder. The validation check exchanges each input independently with the same donor at least five seconds away. The map comparison uses the same camera estimate as the weak labels. It has calibration information unavailable to the network. Errors measure pixel disagreement with the projected trace. Independent lane placement remains unverified. Nearby locations can occur in multiple drives.

## Read the predictions

`model(rgb, nodes, arms)` returns a [Prediction](ribbon01.py). RGB is float32 in [0, 1] with shape B × 3 × 108 × 192. The graph tensors are B × 15 × 8 and B × 15 × 6 × 5. Use `prediction.probabilities` for the B × 3 path softmax and `prediction.pixels()` for B × 15 × 180 × 320 probability maps. Each planned station sums to one. Padded stations sum to zero.

The compressed archive stores the exact factors. To recover the first frame without loading a full drive of dense heatmaps, run this from the repository root with `run` set as above.

```sh
.venv/bin/python - "$run/test/predictions.npz" <<'PY'
import sys
import numpy as np

with np.load(sys.argv[1]) as d:
    p = d["probabilities"][0]
    pixels = np.einsum("k,knh,knw->nhw", p, d["y"][0], d["x"][0])
    pixels *= d["planned"][0, :, None, None]
    print(p, pixels.shape, d["best_px"][0, d["planned"][0]])
PY
```

`paths` contains grid indices in (column, row) order. `paths_px` and `best_px` use the original video resolution. Use `planned` for inference and `valid` only for scoring. The test replay shows all matched samples, including unscored ones, and skips unmatched intervals. Left shading shows relative peak density over 5–45 m, normalized per frame. The right panel compares the selected path with projected map geometry and eligible reference dots. The probabilities have not been calibrated for driving decisions.
