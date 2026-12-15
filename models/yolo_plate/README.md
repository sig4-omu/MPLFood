# Plate detection

YOLO was used to detect plate bounding boxes during preprocessing. The weights are not distributed.

The paper's experiments use the plate crops and volume maps in `MPLFood_crops.zip`; they do not
require the detector weights. The archive also includes `bbox_gt.jsonl`, the final bounding boxes
after selection and manual correction.

To rebuild crops from the released raw images, place the released `bbox_gt.jsonl` at
`preprocessing/plate_crop/_out/yolo_bbox/bbox_gt.jsonl` and follow
[the preprocessing instructions](../../preprocessing/plate_crop/README.md).
Running detection on new images requires separately supplied weights at
`models/yolo_plate/yolo_plate.pt`.
