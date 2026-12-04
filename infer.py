"""Streamlit 없이 먼저 실행하는 YOLO 객체 탐지."""
from pathlib import Path
import argparse

from PIL import Image, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="YOLO11 nano CPU 객체 탐지")
    parser.add_argument("image", nargs="?", help="입력 이미지 경로")
    parser.add_argument("--source", help="입력 이미지 경로 (선택)")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf는 0과 1 사이여야 합니다.")
    model_path = ROOT / "models/yolo11n.pt"
    if not model_path.is_file():
        raise SystemExit("모델이 없습니다. python prepare_model.py를 먼저 실행하세요.")
    image_path = args.source or args.image or ROOT / "assets/astronaut.png"
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    model = YOLO(str(model_path))
    result = model.predict(image, conf=args.conf, device="cpu", verbose=False)[0]
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "result.png"
    Image.fromarray(result.plot()[:, :, ::-1]).save(out_path)
    print(f"탐지 개수: {len(result.boxes)}")
    for box in result.boxes:
        print(f"{result.names[int(box.cls.item())]}: {float(box.conf.item()):.3f}")
    print(f"결과 저장: {out_path}")


if __name__ == "__main__":
    main()
