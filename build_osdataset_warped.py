# 构建与 src/datasets/osdataset.py 当前读取逻辑兼容的合成 warped OSDataset。
#
# 这个脚本面向“只有原始光学-SAR 图像对，没有 truth_flow 标注”的场景，
# 用来生成当前仓库监督训练所需的数据：warped 后的 SAR 图像和对应的稠密位移场 .flo。
#
# 支持两种原始输入结构：
# 1. raw_root/train/opt1.png, sar1.png
# 2. raw_root/train/image_pair/1_opt.tif, 1_sar.tif
#
# 因此，如果你当前的数据位于 E:/python/Match/CRFT-main/OSdataset/512/train/opt1.png
# 这种形式，那么可直接把 E:/python/Match/CRFT-main/OSdataset/512 作为 --raw_root 传入。
#
# 生成后的目录结构如下：
#
# datasets/OSdataset/
#   train/
#     warped/
#       512_15Trans0.1Scale30Rot/
#         image_pair/
#           <pair_id>_opt.tif
#           <pair_id>_sar_warped.tif
#         truth_flow/
#           <pair_id>.flo
#   val/
#     warped/...
#   test/
#     warped/...
#   train_list.txt
#   val_list.txt
#   test_list.txt
#
# 当前脚本的作用：
# 1. 保持 optical 图像不动，作为配准参考图像。
# 2. 对 SAR 图像施加微小随机仿射扰动。
# 3. 保存扰动后的 SAR 图像为 <pair_id>_sar_warped.tif。
# 4. 根据已知仿射变换，计算每个像素的稠密位移场 truth_flow。
# 5. 将位移场按 Middlebury .flo 格式写入 truth_flow/<pair_id>.flo。
# 6. 为 train / val / test 自动生成当前仓库需要的 *_list.txt。
#
# 这里采用的 flow 定义为：
#   flow[y, x] = [source_x - x, source_y - y]
# 其中 (x, y) 是 warped 后 SAR 图像中的像素坐标，(source_x, source_y) 是它在原始 SAR 图像中的采样位置。
# 这样生成的 .flo 是一个稠密 2D 位移场，可直接被 src/utils/dataset.py 中的 read_flow() 读取。

import argparse
import os
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger


MAGIC = 202021.25
DEFAULT_VARIANT = "512_15Trans0.1Scale30Rot"
IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate warped OSDataset data and truth_flow labels from original optical-SAR pairs."
    )
    parser.add_argument(
        "--raw_root",
        type=str,
        default="/root/autodl-tmp/OSdataset/512",
        help=(
            "原始数据根目录。支持两种结构："
            "(1) raw_root/train/opt1.png 与 sar1.png；"
            "(2) raw_root/train/image_pair/1_opt.tif 与 1_sar.tif。"
            "对于你当前的数据，可直接传入 /root/autodl-tmp/OSdataset/512"
        ),
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="CRFT/Datasets/OSdataset",
        help="输出根目录，用于构建仓库兼容的 OSDataset 结构。",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
        help="Dataset splits to process.",
    )
    parser.add_argument(
        "--variant_name",
        type=str,
        default=DEFAULT_VARIANT,
        help="Warped subdirectory name. Keep the default to match src/datasets/osdataset.py.",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=512,
        help="Resize both optical and SAR images to a fixed square size before warping.",
    )
    parser.add_argument(
        "--max_translation",
        type=float,
        default=8.0,
        help="Maximum absolute translation in pixels for x/y directions.",
    )
    parser.add_argument(
        "--max_rotation",
        type=float,
        default=2.0,
        help="Maximum absolute rotation angle in degrees.",
    )
    parser.add_argument(
        "--scale_jitter",
        type=float,
        default=0.02,
        help="Scale jitter range around 1.0. Example: 0.02 means scale in [0.98, 1.02].",
    )
    parser.add_argument(
        "--interpolation",
        type=str,
        default="linear",
        choices=["nearest", "linear", "cubic"],
        help="Interpolation mode used for image resize and warping.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=66,
        help="Random seed for reproducible perturbations.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing generated files.",
    )
    return parser.parse_args()


def get_interpolation(name: str) -> int:
    table = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
    }
    return table[name]


def read_gray_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return image


def write_flo(path: Path, flow_hw2: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if flow_hw2.ndim != 3 or flow_hw2.shape[2] != 2:
        raise ValueError(f"Flow must have shape [H, W, 2], got {flow_hw2.shape}")

    h, w, _ = flow_hw2.shape
    with open(path, "wb") as f:
        np.array([MAGIC], dtype=np.float32).tofile(f)
        np.array([w], dtype=np.int32).tofile(f)
        np.array([h], dtype=np.int32).tofile(f)
        flow_hw2.astype(np.float32).tofile(f)


class PairResolver:
    """在原始目录中解析 optical-SAR 图像对，兼容两套命名规则。"""

    def __init__(self, image_pair_dir: Path):
        self.image_pair_dir = image_pair_dir

    def iter_pairs(self) -> Iterable[Tuple[str, Path, Path]]:
        if not self.image_pair_dir.exists():
            raise FileNotFoundError(f"Directory not found: {self.image_pair_dir}")

        seen_pair_ids = set()
        files = sorted(
            path for path in self.image_pair_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        for path in files:
            pair_id = self.extract_pair_id_from_opt(path)
            if pair_id is None or pair_id in seen_pair_ids:
                continue
            sar_path = self.find_sar_path(pair_id)
            seen_pair_ids.add(pair_id)
            yield pair_id, path, sar_path

    def extract_pair_id_from_opt(self, path: Path) -> Optional[str]:
        stem = path.stem
        if stem.endswith("_opt"):
            return stem[:-4]
        if stem.startswith("opt") and len(stem) > 3:
            return stem[3:]
        return None

    def find_sar_path(self, pair_id: str) -> Path:
        candidates = [
            f"sar{pair_id}",
            f"SAR{pair_id}",
            f"{pair_id}_sar",
            f"{pair_id}_SAR",
            f"{pair_id}_sar_raw",
            f"{pair_id}_sar_original",
        ]
        for base in candidates:
            for ext in IMAGE_EXTENSIONS:
                candidate = self.image_pair_dir / f"{base}{ext}"
                if candidate.exists():
                    return candidate
        raise FileNotFoundError(
            f"Could not find a SAR image for pair_id={pair_id} in {self.image_pair_dir}. "
            f"Expected names like sar{pair_id}.png or {pair_id}_sar.tif"
        )


def sample_affine_params(
    rng: np.random.Generator,
    max_translation: float,
    max_rotation: float,
    scale_jitter: float,
) -> Tuple[float, float, float, float]:
    tx = rng.uniform(-max_translation, max_translation)
    ty = rng.uniform(-max_translation, max_translation)
    angle = rng.uniform(-max_rotation, max_rotation)
    scale = rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter)
    return tx, ty, angle, scale


def build_affine_matrix(
    width: int,
    height: int,
    tx: float,
    ty: float,
    angle_deg: float,
    scale: float,
) -> np.ndarray:
    center = (width * 0.5, height * 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    return matrix.astype(np.float32)


def resize_to_square(image: np.ndarray, image_size: int, interpolation: int) -> np.ndarray:
    return cv2.resize(image, (image_size, image_size), interpolation=interpolation)


def compute_forward_mapping_flow(matrix: np.ndarray, width: int, height: int) -> np.ndarray:
    # Forward flow used for CRFT supervision:
    # image0(optical/original grid) -> image1(warped SAR).
    # For each source pixel (x, y), store M(x, y) - (x, y).
    # 为了构建监督训练所需的 truth_flow，这里对每个输出像素 (x, y) 计算它在原始 SAR 图像中
    # 对应的采样坐标 (xs, ys)，然后保存位移 [xs - x, ys - y]。
    matrix_3x3 = np.vstack([matrix, [0.0, 0.0, 1.0]]).astype(np.float32)
    forward = matrix_3x3[:2]

    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    ones = np.ones_like(grid_x)
    source_coords = np.stack([grid_x, grid_y, ones], axis=-1)  # [H, W, 3]
    target_coords = source_coords @ forward.T  # [H, W, 2]

    flow_x = target_coords[..., 0] - grid_x
    flow_y = target_coords[..., 1] - grid_y
    return np.stack([flow_x, flow_y], axis=-1).astype(np.float32)


def warp_image(image: np.ndarray, matrix: np.ndarray, width: int, height: int, interpolation: int) -> np.ndarray:
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def maybe_write_image(path: Path, image: np.ndarray, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    ensure_parent(path)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise IOError(f"Failed to write image: {path}")


def process_pair(
    pair_id: str,
    opt_path: Path,
    sar_path: Path,
    out_opt_path: Path,
    out_sar_path: Path,
    out_flow_path: Path,
    image_size: int,
    rng: np.random.Generator,
    max_translation: float,
    max_rotation: float,
    scale_jitter: float,
    interpolation: int,
    overwrite: bool,
) -> None:
    if out_opt_path.exists() and out_sar_path.exists() and out_flow_path.exists() and not overwrite:
        logger.info(f"Skip existing pair: {pair_id}")
        return

    optical = read_gray_image(opt_path)
    sar = read_gray_image(sar_path)

    optical = resize_to_square(optical, image_size, interpolation)
    sar = resize_to_square(sar, image_size, interpolation)

    tx, ty, angle, scale = sample_affine_params(rng, max_translation, max_rotation, scale_jitter)
    affine = build_affine_matrix(image_size, image_size, tx, ty, angle, scale)

    warped_sar = warp_image(sar, affine, image_size, image_size, interpolation)
    flow_hw2 = compute_forward_mapping_flow(affine, image_size, image_size)

    maybe_write_image(out_opt_path, optical, overwrite)
    maybe_write_image(out_sar_path, warped_sar, overwrite)
    if not out_flow_path.exists() or overwrite:
        write_flo(out_flow_path, flow_hw2)

    logger.info(
        "Generated pair {} | tx={:.3f}, ty={:.3f}, angle={:.3f}, scale={:.5f}",
        pair_id,
        tx,
        ty,
        angle,
        scale,
    )


def build_split(
    raw_root: Path,
    output_root: Path,
    split: str,
    variant_name: str,
    image_size: int,
    rng: np.random.Generator,
    max_translation: float,
    max_rotation: float,
    scale_jitter: float,
    interpolation: int,
    overwrite: bool,
) -> List[str]:
    split_root = raw_root / split
    raw_image_pair_dir = split_root / "image_pair" if (split_root / "image_pair").exists() else split_root
    output_image_pair_dir = output_root / split / "image_pair"
    output_truth_flow_dir = output_root / split / "truth_flow"

    resolver = PairResolver(raw_image_pair_dir)
    pair_ids: List[str] = []

    for pair_id, opt_path, sar_path in resolver.iter_pairs():
        out_opt_path = output_image_pair_dir / f"{pair_id}_opt.tif"
        out_sar_path = output_image_pair_dir / f"{pair_id}_sar_warped.tif"
        out_flow_path = output_truth_flow_dir / f"{pair_id}.flo"

        process_pair(
            pair_id=pair_id,
            opt_path=opt_path,
            sar_path=sar_path,
            out_opt_path=out_opt_path,
            out_sar_path=out_sar_path,
            out_flow_path=out_flow_path,
            image_size=image_size,
            rng=rng,
            max_translation=max_translation,
            max_rotation=max_rotation,
            scale_jitter=scale_jitter,
            interpolation=interpolation,
            overwrite=overwrite,
        )
        pair_ids.append(pair_id)

    return pair_ids


def write_list_file(output_root: Path, split: str, pair_ids: List[str]) -> None:
    list_path = output_root / f"{split}_list.txt"
    with open(list_path, "w", encoding="utf-8") as f:
        for pair_id in pair_ids:
            f.write(f"{pair_id}\n")
    logger.info(f"Wrote list file: {list_path} ({len(pair_ids)} pairs)")


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root)
    output_root = Path(args.output_root)
    interpolation = get_interpolation(args.interpolation)
    rng = np.random.default_rng(args.seed)

    logger.info("Raw root: {}", raw_root)
    logger.info("Output root: {}", output_root)
    logger.info("Variant directory: {}", args.variant_name)

    for split in args.splits:
        logger.info("Processing split: {}", split)
        pair_ids = build_split(
            raw_root=raw_root,
            output_root=output_root,
            split=split,
            variant_name=args.variant_name,
            image_size=args.image_size,
            rng=rng,
            max_translation=args.max_translation,
            max_rotation=args.max_rotation,
            scale_jitter=args.scale_jitter,
            interpolation=interpolation,
            overwrite=args.overwrite,
        )
        write_list_file(output_root, split, pair_ids)

    logger.info("Done.")


if __name__ == "__main__":
    main()
