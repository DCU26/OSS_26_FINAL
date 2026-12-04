"""수업 전에 공식 YOLO11 nano 모델을 다운로드하고 SHA-256을 확인합니다."""
from pathlib import Path
import hashlib
import urllib.request

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "models" / "yolo11n.pt"
URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    TARGET.parent.mkdir(exist_ok=True)
    if TARGET.is_file():
        if sha256(TARGET) == SHA256:
            print("모델 준비 완료: 기존 파일의 SHA-256이 일치합니다.")
            return
        raise SystemExit("기존 모델의 SHA-256이 다릅니다. 파일을 옮긴 뒤 다시 실행하세요.")
    temporary = TARGET.with_suffix(".pt.part")
    print("공식 배포처에서 YOLO11 nano 모델을 다운로드합니다 (약 5.4 MiB).")
    try:
        with urllib.request.urlopen(URL, timeout=60) as response:
            with temporary.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        if sha256(temporary) != SHA256:
            raise ValueError("다운로드 파일의 SHA-256이 예상값과 다릅니다.")
        temporary.replace(TARGET)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise SystemExit(
            f"다운로드 실패: {exc}\n"
            "인터넷/학교 방화벽을 확인하거나 교수자가 준비한 검증된 모델 파일을 "
            "models/yolo11n.pt에 복사하세요."
        ) from exc
    print(f"모델 준비 완료: {TARGET}")
    print(f"SHA-256: {SHA256}")


if __name__ == "__main__":
    main()
