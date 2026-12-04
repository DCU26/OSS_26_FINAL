"""완성 예제: 로컬 PC의 CPU에서 이미지 객체 탐지."""
from pathlib import Path
from threading import Lock
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "yolo11n.pt"
CONFIDENCE = 0.25  # 실습: 0.80으로 바꾸고 같은 이미지의 결과를 비교하세요.


@st.cache_resource
def load_model():
    """페이지가 다시 실행되어도 모델을 재사용합니다."""
    # 캐시된 모델을 여러 세션이 동시에 호출하지 않도록 잠금도 공유합니다.
    return YOLO(str(MODEL_PATH)), Lock()


st.set_page_config(page_title="AI 이미지 객체 탐지", layout="wide")
st.title("AI 이미지 객체 탐지 26121043학번 김유한")  # 실습: 나만의 제목으로 수정하세요.
st.write("JPG 또는 PNG 이미지를 올린 뒤 탐지 시작을 누르세요.")
st.caption("YOLO11 nano · CPU 추론 · 모델을 재학습하지 않습니다.")

use_example = st.checkbox("제공 예제 이미지 사용")
uploaded = st.file_uploader("이미지 선택", type=["jpg", "jpeg", "png"])
image_source = ROOT / "assets" / "astronaut.png" if use_example else uploaded

if image_source is None:
    st.info("이미지를 업로드하거나 '제공 예제 이미지 사용'을 선택하세요.")
    st.stop()

if uploaded is not None and not use_example and uploaded.size > 10 * 1024 * 1024:
    st.warning("실습에서는 10MB 이하의 이미지를 사용하세요.")
    st.stop()

try:
    # EXIF 회전 방향을 반영하고, 흑백/RGBA 이미지도 RGB로 통일합니다.
    with Image.open(image_source) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1600, 1600))
except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
    st.error("이미지를 읽지 못했습니다. 정상적인 JPG 또는 PNG 파일을 선택하세요.")
    st.stop()

left, right = st.columns(2)
left.image(image, caption="원본 이미지", width="stretch")

if st.button("탐지 시작", type="primary"):
    if not MODEL_PATH.is_file():
        st.error("모델 파일이 없습니다. 터미널에서 python prepare_model.py를 실행하세요.")
        st.stop()
    try:
        with st.spinner("CPU에서 객체를 찾고 있습니다..."):
            model, model_lock = load_model()
            with model_lock:
                result = model.predict(
                    image, conf=CONFIDENCE, device="cpu", verbose=False
                )[0]
        # Ultralytics의 plot() 결과는 BGR, Streamlit 기본 표시는 RGB입니다.
        annotated_rgb = result.plot()[:, :, ::-1]
        right.image(annotated_rgb, caption="탐지 결과", width="stretch")
        buffer = BytesIO()
        Image.fromarray(annotated_rgb).save(buffer, format="PNG")
        right.download_button(
            label="탐지 결과 이미지 다운로드",
            data=buffer.getvalue(),
            file_name="detection_result.png",
            mime="image/png",
            on_click="ignore",
        )

        count = len(result.boxes)
        if count == 0:
            st.warning("현재 임계값에서 찾은 객체가 없습니다. 다른 이미지도 비교하세요.")
        else:
            st.success("탐지가 끝났습니다. 원본과 결과를 비교해보세요.")
        st.caption(f"Confidence 임계값: {CONFIDENCE:.2f}. 점수는 정답률이 아닙니다.")
    except Exception as exc:
        st.error("모델 실행에 실패했습니다. 아래 오류와 README의 문제 해결을 확인하세요.")
        st.code(f"{type(exc).__name__}: {exc}")

st.caption("위젯을 바꾸면 화면이 다시 실행됩니다. 탐지 시작을 다시 눌러 결과를 확인하세요.")
