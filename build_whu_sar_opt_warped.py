import argparse
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from loguru import logger


MAGIC = 202021.25
IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
PatchEntry = Tuple[str, np.ndarray, np.ndarray]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split WHU-SAR-OPT into 512 patches and generate warped SAR with truth_flow labels."
    )
    parser.add_argument(
        "--opt_root",
        type=str,
        default="whu-opt-sar/optical",
        help="Directory containing optical images. Matching files will be saved as <pair_id>_opt.tif.",
    )
    parser.add_argument(
        "--sar_root",
        type=str,
        default="whu-opt-sar/sar",
        help="Directory containing SAR images with filenames matching optical images. Output uses OSDataset-style names.",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="CRFT/Dataset/WHUdataset",
        help="Output dataset root.",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=512,
        help="Patch size for cropping.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=512,
        help="Sliding window stride.",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7,
        help="Train split ratio.",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.15,
        help="Validation split ratio.",
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.15,
        help="Test split ratio.",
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
        help="Scale jitter range around 1.0.",
    )
    parser.add_argument(
        "--interpolation",
        type=str,
        default="linear",
        choices=["nearest", "linear", "cubic"],
        help="Interpolation mode used for warping.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=66,
        help="Random seed for reproducible split and perturbations.",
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


def compute_inverse_mapping_flow(matrix: np.ndarray, width: int, height: int) -> np.ndarray:
    matrix_3x3 = np.vstack([matrix, [0.0, 0.0, 1.0]]).astype(np.float32)
    inverse = np.linalg.inv(matrix_3x3)[:2]

    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    ones = np.ones_like(grid_x)
    target_coords = np.stack([grid_x, grid_y, ones], axis=-1)
    source_coords = target_coords @ inverse.T

    flow_x = source_coords[..., 0] - grid_x
    flow_y = source_coords[..., 1] - grid_y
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


def write_list_file(output_root: Path, split: str, pair_ids: Sequence[str]) -> None:
    list_path = output_root / f"{split}_list.txt"
    with open(list_path, "w", encoding="utf-8") as f:
        for pair_id in pair_ids:
            f.write(f"{pair_id}\n")
    logger.info("Wrote list file: {} ({}) pairs", list_path, len(pair_ids))


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    ratio_sum = train_ratio + val_ratio + test_ratio
    if not np.isclose(ratio_sum, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}")


def collect_pairs(opt_root: Path, sar_root: Path) -> List[Tuple[str, Path, Path]]:
    if not opt_root.exists():
        raise FileNotFoundError(f"Optical directory not found: {opt_root}")
    if not sar_root.exists():
        raise FileNotFoundError(f"SAR directory not found: {sar_root}")

    opt_files = sorted(
        path for path in opt_root.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not opt_files:
        raise FileNotFoundError(f"No image files found in optical directory: {opt_root}")

    pairs: List[Tuple[str, Path, Path]] = []
    missing = []
    for opt_path in opt_files:
        sar_path = sar_root / opt_path.name
        if not sar_path.exists():
            missing.append(opt_path.name)
            continue
        pairs.append((opt_path.stem, opt_path, sar_path))

    if missing:
        preview = ", ".join(missing[:10])
        raise FileNotFoundError(
            f"Missing matching SAR files for {len(missing)} optical images. Examples: {preview}"
        )

    return pairs


def compute_positions(length: int, patch_size: int, stride: int) -> List[int]:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    if length < patch_size:
        return []

    positions = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def iter_patches(base_name: str, opt_image: np.ndarray, sar_image: np.ndarray, patch_size: int, stride: int) -> Iterable[Tuple[str, np.ndarray, np.ndarray]]:
    if opt_image.shape != sar_image.shape:
        raise ValueError(f"Shape mismatch for pair {base_name}: {opt_image.shape} vs {sar_image.shape}")

    height, width = opt_image.shape[:2]
    y_positions = compute_positions(height, patch_size, stride)
    x_positions = compute_positions(width, patch_size, stride)
    if not y_positions or not x_positions:
        logger.warning("Skip {} because image size {}x{} is smaller than patch_size={}", base_name, width, height, patch_size)
        return

    for top in y_positions:
        for left in x_positions:
            pair_id = base_name
            if top != 0 or left != 0:
                pair_id = f"{base_name}_{top}_{left}"
            opt_patch = opt_image[top:top + patch_size, left:left + patch_size]
            sar_patch = sar_image[top:top + patch_size, left:left + patch_size]
            yield pair_id, opt_patch, sar_patch


def collect_patch_entries(opt_root: Path, sar_root: Path, patch_size: int, stride: int) -> List[PatchEntry]:
    patch_entries: List[PatchEntry] = []
    for base_name, opt_path, sar_path in collect_pairs(opt_root, sar_root):
        opt_image = read_gray_image(opt_path)
        sar_image = read_gray_image(sar_path)
        for patch_entry in iter_patches(base_name, opt_image, sar_image, patch_size, stride):
            patch_entries.append(patch_entry)
    if not patch_entries:
        raise RuntimeError("No patches were generated from the input dataset.")
    return patch_entries


def split_patch_entries(
    patch_entries: Sequence[PatchEntry],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> List[Tuple[str, List[PatchEntry]]]:
    indices = np.arange(len(patch_entries))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    train_count = int(len(indices) * train_ratio)
    val_count = int(len(indices) * val_ratio)
    test_count = len(indices) - train_count - val_count
    test_target = int(len(indices) * test_ratio)
    if abs(test_count - test_target) > 1:
        raise ValueError(
            f"Rounded split sizes are inconsistent: test_count={test_count}, expected about {test_target}"
        )

    train_end = train_count
    val_end = train_end + val_count

    split_indices = {
        "train": indices[:train_end],
        "val": indices[train_end:val_end],
        "test": indices[val_end:],
    }

    return [
        (split, [patch_entries[i] for i in split_ids])
        for split, split_ids in split_indices.items()
    ]


def process_patch(
    pair_id: str,
    optical: np.ndarray,
    sar: np.ndarray,
    output_root: Path,
    split: str,
    rng: np.random.Generator,
    patch_size: int,
    max_translation: float,
    max_rotation: float,
    scale_jitter: float,
    interpolation: int,
    overwrite: bool,
) -> None:
    output_image_pair_dir = output_root / split / "image_pair"
    output_truth_flow_dir = output_root / split / "truth_flow"

    out_opt_path = output_image_pair_dir / f"{pair_id}_opt.tif"
    out_sar_path = output_image_pair_dir / f"{pair_id}_sar_warped.tif"
    out_flow_path = output_truth_flow_dir / f"{pair_id}.flo"

    if out_opt_path.exists() and out_sar_path.exists() and out_flow_path.exists() and not overwrite:
        return

    tx, ty, angle, scale = sample_affine_params(rng, max_translation, max_rotation, scale_jitter)
    affine = build_affine_matrix(patch_size, patch_size, tx, ty, angle, scale)
    warped_sar = warp_image(sar, affine, patch_size, patch_size, interpolation)
    flow_hw2 = compute_inverse_mapping_flow(affine, patch_size, patch_size)

    maybe_write_image(out_opt_path, optical, overwrite)
    maybe_write_image(out_sar_path, warped_sar, overwrite)
    if not out_flow_path.exists() or overwrite:
        write_flo(out_flow_path, flow_hw2)


def build_dataset(args: argparse.Namespace) -> None:
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    opt_root = Path(args.opt_root)
    sar_root = Path(args.sar_root)
    output_root = Path(args.output_root)
    interpolation = get_interpolation(args.interpolation)

    logger.info("Collecting patches from optical={} and sar={}", opt_root, sar_root)
    patch_entries = collect_patch_entries(opt_root, sar_root, args.patch_size, args.stride)
    split_entries = split_patch_entries(
        patch_entries,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed,
    )
    rng = np.random.default_rng(args.seed)

    for split, entries in split_entries:
        logger.info("Processing split {} with {} patches", split, len(entries))
        pair_ids: List[str] = []
        for pair_id, opt_patch, sar_patch in entries:
            process_patch(
                pair_id=pair_id,
                optical=opt_patch,
                sar=sar_patch,
                output_root=output_root,
                split=split,
                rng=rng,
                patch_size=args.patch_size,
                max_translation=args.max_translation,
                max_rotation=args.max_rotation,
                scale_jitter=args.scale_jitter,
                interpolation=interpolation,
                overwrite=args.overwrite,
            )
            pair_ids.append(pair_id)
        write_list_file(output_root, split, pair_ids)

    logger.info("Done.")


def main() -> None:
    args = parse_args()
    build_dataset(args)


if __name__ == "__main__":
    main()
