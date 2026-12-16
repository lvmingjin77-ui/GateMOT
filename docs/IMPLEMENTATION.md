# Implementation

Implementation details for the DLA models and the [per-dataset scripts](DATA_AND_TRAINING.md#main-experiments).

The scripts use the manuscript settings for GateMOT. This package has not been benchmarked against those runs.

## Q-Attention

`src/lib/model/networks/base_model.py` implements each task-specific operator. With input `X`, the checkpoint names `conv1`, `conv2`, and `conv3` are the Value, Key, and Query projections respectively.

`V = Wv(X)`, `K = Wk(X)`, `G = sigmoid(Wq(X))`

`Y = BN(Wf(concat(V, MaxPool3x3(K * G))))`

All projections/fusion are 1×1 convolutions. The pool has stride 1 and padding 1. There is no global affinity matrix or spatial softmax. The ungated Value is retained in both normal and BN-fused inference. A ReLU and final 1×1 predictor follow the transform. Query selection and local aggregation remain separate from global pairwise aggregation, which is absent.

DLA-34 supplies 64 input channels and DLA-60 supplies 128. Both use 256 intermediate channels. `--num_head_conv 1` is the provided configuration. Larger values stack the specified number of Q-Attention or convolutional blocks. For appearance, a 3×3 convolution maps 256 channels to 128, followed by batch normalization, ReLU and a 1×1 projection to 128 dimensions. This extra stage is shared by the Conv and Q-Attention variants.

The shell scripts select Q-Attention by default. Use `USE_QATTN=0` for the Conv baseline and keep this setting fixed for training and inference.

| Head | Output | Role |
|---|---:|---|
| hm | number of classes | center heatmap |
| reg | 2 | sub-cell center offset |
| ltrb_amodal | 4 | box sides relative to center |
| tracking | 2 | previous-frame displacement |
| reid | 128 | appearance embedding |
| wh | 2 | auxiliary width/height training output |

Inference decodes boxes from `ltrb_amodal`, not the auxiliary `wh` head. Default online association requires the detection, motion, and ReID outputs.

## Encoder and DCN

Current RGB, previous RGB, and previous center heatmap pass through separate stems and are added.

Modulated DCN uses `torchvision.ops.deform_conv2d`, retaining the DCNv2 parameter names, offset/mask projection, and tensor shapes. No separately compiled DCNv2 extension is needed.

The encoder pads the current frame, previous frame and previous heatmap on the right and bottom to multiples of 32 when necessary. The feature map is cropped before the heads. A 1080×1920 input therefore uses 1088×1920 inside DLA and a 270×480 prediction grid. The default 608×1088 canvas needs no internal padding. These are the dimensions of this implementation.

## Loss and optimization

The box loss defaults to 0.1 × (L1 + SIoU). The manuscript specifies the combined weight. The two terms receive equal coefficients in this implementation. Set `--siou_weight` to override the absolute SIoU coefficient. Distance and shape penalties apply to disjoint boxes as well. The auxiliary size loss has weight 0.1. The identity loss has weight 0.5 on DanceTrack and 1 elsewhere. All other task weights are 1. The trainer multiplies the total loss by the per-process batch size.

The scripts use Adam with weight decay 1e-4 and linear warmup over two epochs for BEE24 and three elsewhere. The learning rate drops tenfold after the specified step epoch.

## Augmentation

Both training and inference normalize OpenCV channels using the mean and standard deviation in `GenericDataset`, then supply RGB to the encoder. Preprocessing fits the source image inside the input canvas with padding on the right and bottom. The current frame and its predecessor share the spatial transform. At sequence start, the current frame is reused with an empty previous heatmap. Uniform affine jitter uses up to 10% translation per axis and 40% scale variation. BEE24 uses rotations up to 15 degrees. The flip probability is 0.5 except on SportsMOT, where it is zero. Brightness, contrast and saturation vary by 20% and hue by 0.1 turns. Previous centers receive Gaussian jitter with scale 0.05. Dropping a center (probability 0.4) and adding a false center (probability 0.1) are independent draws. Both affect only the heatmap. Motion supervision uses the annotated previous center. Training target capacity follows the largest annotation list in the split. `--K` limits decoding candidates only.

## Association

Online association is implemented in `src/lib/tracker_zoo/dctrack.py`.

| Operation | Implementation default |
|---|---|
| Detection threshold | 0.4 |
| New track threshold | 0.5 on DanceTrack, 0.4 elsewhere |
| Motion assignment | IoU ≥0.2 on BEE24, ≥0.3 elsewhere |
| Lost-track appearance assignment | cosine similarity ≥0.5 on BEE24, ≥0.7 on DanceTrack, ≥0.6 elsewhere |
| Appearance geometric gate | IoU ≥0.1 between the current box and the last observed track box |
| Lost-track lifetime | 20 frames BEE24, 30 otherwise |

The tracker translates both corners of the current box by the backward displacement. The first stage solves the linear assignment problem with lap.lapjv (Jonker-Volgenant) to match these boxes to active tracks. The command-line flag for this mode is --hungarian. Pass `--greedy` to change this first assignment. Remaining detections can recover tracks that were already lost at the start of the frame by cosine similarity with an IoU gate. New tracks activate immediately at the initialization threshold. Matched tracks store the current box and refined center directly. The next heatmap uses those centers.

The appearance update is `normalize(0.4 * (1-score) * old + 0.6 * score * new)`. Motion targets are `previous_center - current_integer_cell`; postprocessing accounts for the refined current center, and back-projection adds the resulting offset.

## Evaluation

The annotation manifest is the source of truth for frame membership. Frames with no predicted objects still count as misses when GT objects exist. Internal CLEAR evaluation is diagnostic. TrackEval bundles consistently filter and renumber GT and predictions for half-validation, preserving the originals. MOT17/MOT20 use MOTChallenge preprocessing. Other supported datasets are treated as a single tracked class without MOT pedestrian-class preprocessing.

## Experiment configuration

Each dataset has its own training and testing scripts, such as [train_dance.sh](../scripts/train_dance.sh) and [test_dance.sh](../scripts/test_dance.sh). [decoder_args.sh](../scripts/decoder_args.sh) supplies shared decoder options and dataset-specific association costs and warmup epochs. Training records the resolved options in `run_config.json`.

## Frozen-head analysis (Supplementary Table XIX)

The archived head-level measurements are in `diagnostics/reference.csv`.
See [the diagnostic protocol](../diagnostics/README.md) for the inputs and the correspondence between CSV columns and tables.
