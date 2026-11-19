# Copyright (c) Facebook, Inc. and its affiliates.
import argparse
import glob
import json
import multiprocessing as mp
import numpy as np
import os
from pathlib import Path
import tempfile
import time
import warnings
import cv2
import tqdm
import torch
from PIL import Image

from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.data.detection_utils import read_image
from detectron2.utils.env import seed_all_rng
from detectron2.utils.logger import setup_logger

from diffusiondet.predictor import VisualizationDemo
from diffusiondet import add_diffusiondet_config, add_mobilenetv4_config
from diffusiondet.util.model_ema import add_model_ema_configs

# constants
WINDOW_NAME = "DiffusionDet detections"
LPI_CLASSES = ["LFM", "NLFM", "BPSK", "BFSK", "Frank"]
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def is_lpi_config(cfg):
    return cfg.EXPERIMENT.DATASET == "lpi" or any(
        name.startswith("lpi_") for name in cfg.DATASETS.TEST
    )


def setup_cfg(args):
    # load config from file and command-line arguments
    cfg = get_cfg()
    # To use demo for Panoptic-DeepLab, please uncomment the following two lines.
    # from detectron2.projects.panoptic_deeplab import add_panoptic_deeplab_config  # noqa
    # add_panoptic_deeplab_config(cfg)
    add_diffusiondet_config(cfg)
    add_mobilenetv4_config(cfg)
    add_model_ema_configs(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    if args.weights:
        if "MODEL.WEIGHTS" in args.opts:
            raise ValueError("--weights 与 --opts MODEL.WEIGHTS 只能指定一种")
        cfg.MODEL.WEIGHTS = str(Path(args.weights).expanduser().resolve())
    if args.seed is not None:
        cfg.SEED = args.seed
    if is_lpi_config(cfg):
        if not args.weights and "MODEL.WEIGHTS" not in args.opts:
            raise ValueError("LPI 图片推理必须显式指定 --weights 或 --opts MODEL.WEIGHTS")
        weights = Path(cfg.MODEL.WEIGHTS).expanduser().resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"完整训练权重不存在：{weights}")
        cfg.MODEL.WEIGHTS = str(weights)
        cfg.MODEL.TIMM.PRETRAINED = False
        if cfg.SEED < 0:
            raise ValueError("LPI 推理必须使用非负固定 seed")
        if cfg.MODEL.DiffusionDet.NUM_CLASSES != len(LPI_CLASSES):
            raise ValueError("LPI 配置必须使用五类检测头")
        # 图片 demo 不依赖本地 COCO 标注即可显示正确类别。
        for name in cfg.DATASETS.TEST:
            MetadataCatalog.get(name).set(
                thing_classes=LPI_CLASSES,
                thing_dataset_id_to_contiguous_id={i + 1: i for i in range(5)},
            )
    # Set score_threshold for builtin models
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = args.confidence_threshold
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.confidence_threshold
    cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH = args.confidence_threshold
    cfg.freeze()
    return cfg


def load_complete_checkpoint(model, weights):
    """只允许参数名和 shape 完整匹配的 DiffusionDet 权重进入 LPI 推理。"""
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    actual = checkpoint.get("model") if isinstance(checkpoint, dict) else None
    expected = model.state_dict()
    if not isinstance(actual, dict) or set(actual) != set(expected):
        raise ValueError("DiffusionDet checkpoint 参数名不完整匹配，拒绝部分加载")
    if any(
        not isinstance(actual[key], torch.Tensor) or actual[key].shape != value.shape
        for key, value in expected.items()
    ):
        raise ValueError("DiffusionDet checkpoint 参数 shape 不完整匹配，拒绝部分加载")
    model.load_state_dict(actual, strict=True)


def expand_image_inputs(inputs):
    """展开目录及多组 glob，去重后固定顺序，避免输入顺序影响框扩散。"""
    found = set()
    for value in inputs:
        candidate = Path(value).expanduser()
        matches = list(candidate.iterdir()) if candidate.is_dir() else [
            Path(path) for path in glob.glob(str(candidate), recursive=True)
        ]
        images = {
            path.resolve() for path in matches
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        }
        if not images:
            raise ValueError(f"未找到可读取的图片：{value}")
        found.update(images)
    return sorted(found)


def image_outputs(inputs, output, save_json):
    """在模型构建前检查所有输出冲突；实际写入仍使用独占创建。"""
    if not output:
        return {}
    destination = Path(output).expanduser().absolute()
    single_file = destination.suffix.lower() in IMAGE_EXTENSIONS and not destination.is_dir()
    if single_file and len(inputs) != 1:
        raise ValueError("多图推理的 --output 必须是目录")
    planned = {}
    used = set()
    for path in inputs:
        image = destination if single_file else destination / path.name
        metadata = image.with_suffix(".json") if save_json else None
        for target in (image, metadata):
            if target is None:
                continue
            if target in used:
                raise ValueError(f"输入文件名冲突，将产生重复输出：{target}")
            if target.exists():
                raise FileExistsError(f"拒绝覆盖已有输出：{target}")
            used.add(target)
        planned[path] = (image, metadata)
    return planned


def prediction_json(predictions, image, source, cfg, metadata):
    instances = predictions["instances"].to("cpu")
    mapping = getattr(metadata, "thing_dataset_id_to_contiguous_id", {})
    category_ids = {contiguous: category for category, contiguous in mapping.items()}
    detections = []
    order = sorted(range(len(instances)), key=lambda index: -float(instances.scores[index]))
    for index in order:
        class_index = int(instances.pred_classes[index])
        if is_lpi_config(cfg) and not 0 <= class_index < 5:
            raise ValueError(f"预测类别超出 LPI 五类范围：{class_index}")
        x1, y1, x2, y2 = instances.pred_boxes.tensor[index].tolist()
        detections.append({
            "category_id": category_ids.get(class_index, class_index + 1),
            "score": float(instances.scores[index]),
            "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
        })
    return {
        "image": str(source), "width": image.shape[1], "height": image.shape[0],
        "seed": cfg.SEED, "confidence_threshold": cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST,
        "detections": detections,
    }


def save_image_outputs(visualized_output, record, image_path, json_path):
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_format = Image.registered_extensions()[image_path.suffix.lower()]
    with image_path.open("xb") as stream:
        Image.fromarray(visualized_output.get_image()).save(stream, format=image_format)
    if json_path is not None:
        with json_path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")


def get_parser():
    parser = argparse.ArgumentParser(description="DiffusionDet 图片／视频推理；LPI 图片同时导出框图与 JSON。")
    parser.add_argument(
        "--config-file",
        default="configs/experiments/lpi/lpi-001.yaml",
        metavar="FILE",
        help="path to config file",
    )
    parser.add_argument("--webcam", action="store_true", help="Take inputs from webcam.")
    parser.add_argument("--video-input", help="Path to video file.")
    parser.add_argument("--weights", help="完整训练 checkpoint；LPI 推理必须显式指定。")
    parser.add_argument("--seed", type=int, help="逐图重置的固定种子，默认沿用配置 SEED。")
    parser.add_argument("--save-json", action="store_true", help="与框图一起保存逐图 JSON；LPI 自动启用。")
    parser.add_argument(
        "--input",
        nargs="+",
        help="A list of space separated input images; "
        "or directories/glob patterns such as 'directory/*.jpg'",
    )
    parser.add_argument(
        "--output",
        help="A file or directory to save output visualizations. "
        "If not given, will show output in an OpenCV window.",
    )

    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Minimum score for instance predictions to be shown",
    )
    parser.add_argument(
        "--opts",
        help="Modify config options using the command-line 'KEY VALUE' pairs",
        default=[],
        nargs=argparse.REMAINDER,
    )
    return parser


def test_opencv_video_format(codec, file_ext):
    with tempfile.TemporaryDirectory(prefix="video_format_test") as dir:
        filename = os.path.join(dir, "test_file" + file_ext)
        writer = cv2.VideoWriter(
            filename=filename,
            fourcc=cv2.VideoWriter_fourcc(*codec),
            fps=float(30),
            frameSize=(10, 10),
            isColor=True,
        )
        [writer.write(np.zeros((10, 10, 3), np.uint8)) for _ in range(30)]
        writer.release()
        if os.path.isfile(filename):
            return True
        return False


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    args = get_parser().parse_args()
    setup_logger(name="fvcore")
    logger = setup_logger()
    logger.info("Arguments: " + str(args))

    cfg = setup_cfg(args)
    if is_lpi_config(cfg):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        seed_all_rng(cfg.SEED)
    if args.input:
        args.input = expand_image_inputs(args.input)
        outputs = image_outputs(args.input, args.output, is_lpi_config(cfg) or args.save_json)
    demo = VisualizationDemo(cfg)
    if is_lpi_config(cfg):
        load_complete_checkpoint(demo.predictor.model, cfg.MODEL.WEIGHTS)

    if args.input:
        for path in tqdm.tqdm(args.input, disable=not args.output):
            # use PIL, to be consistent with evaluation
            img = read_image(path, format="BGR")
            start_time = time.time()
            if is_lpi_config(cfg):
                seed_all_rng(cfg.SEED)
            predictions, visualized_output = demo.run_on_image(img)
            logger.info(
                "{}: {} in {:.2f}s".format(
                    path,
                    "detected {} instances".format(len(predictions["instances"]))
                    if "instances" in predictions
                    else "finished",
                    time.time() - start_time,
                )
            )

            if args.output:
                image_path, json_path = outputs[path]
                record = prediction_json(predictions, img, path, cfg, demo.metadata) if json_path else None
                save_image_outputs(visualized_output, record, image_path, json_path)
            else:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.imshow(WINDOW_NAME, visualized_output.get_image()[:, :, ::-1])
                if cv2.waitKey(0) == 27:
                    break  # esc to quit
    elif args.webcam:
        assert args.input is None, "Cannot have both --input and --webcam!"
        assert args.output is None, "output not yet supported with --webcam!"
        cam = cv2.VideoCapture(0)
        for vis in tqdm.tqdm(demo.run_on_video(cam)):
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.imshow(WINDOW_NAME, vis)
            if cv2.waitKey(1) == 27:
                break  # esc to quit
        cam.release()
        cv2.destroyAllWindows()
    elif args.video_input:
        video = cv2.VideoCapture(args.video_input)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames_per_second = video.get(cv2.CAP_PROP_FPS)
        num_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        basename = os.path.basename(args.video_input)
        codec, file_ext = (
            ("x264", ".mkv") if test_opencv_video_format("x264", ".mkv") else ("mp4v", ".mp4")
        )
        if codec == ".mp4v":
            warnings.warn("x264 codec not available, switching to mp4v")
        if args.output:
            if os.path.isdir(args.output):
                output_fname = os.path.join(args.output, basename)
                output_fname = os.path.splitext(output_fname)[0] + file_ext
            else:
                output_fname = args.output
            assert not os.path.isfile(output_fname), output_fname
            output_file = cv2.VideoWriter(
                filename=output_fname,
                # some installation of opencv may not support x264 (due to its license),
                # you can try other format (e.g. MPEG)
                fourcc=cv2.VideoWriter_fourcc(*codec),
                fps=float(frames_per_second),
                frameSize=(width, height),
                isColor=True,
            )
        assert os.path.isfile(args.video_input)
        for vis_frame in tqdm.tqdm(demo.run_on_video(video), total=num_frames):
            if args.output:
                output_file.write(vis_frame)
            else:
                cv2.namedWindow(basename, cv2.WINDOW_NORMAL)
                cv2.imshow(basename, vis_frame)
                if cv2.waitKey(1) == 27:
                    break  # esc to quit
        video.release()
        if args.output:
            output_file.release()
        else:
            cv2.destroyAllWindows()
