from pathlib import Path
from io import BytesIO
from time import perf_counter
from threading import Lock
from collections import Counter

import streamlit as st
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from ultralytics import YOLO


# ==========================================
# 1. 기본 설정
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "yolo11n.pt"
EXAMPLE_IMAGE = ROOT / "assets" / "astronaut.png"

CONFIDENCE = 0.25
INPUT_SIZE = 640
DUPLICATE_IOU = 0.50

MAX_IMAGE_SIZE = 10 * 1024 * 1024


# ==========================================
# 2. YOLO 모델 불러오기
# ==========================================

@st.cache_resource
def load_model():
    """모델을 한 번 불러오고 여러 실행에서 재사용합니다."""
    return YOLO(str(MODEL_PATH)), Lock()


# ==========================================
# 3. 객체 탐지 함수
# ==========================================

def detect(model, model_lock, image, offset_x=0, offset_y=0, conf_threshold=CONFIDENCE):
    """
    이미지에서 객체를 탐지합니다.
    offset_x, offset_y는 분할 이미지의 좌표를
    원본 이미지의 좌표로 변환하기 위한 값입니다.
    """

    with model_lock:
        result = model.predict(
            image,
            conf=conf_threshold,
            imgsz=INPUT_SIZE,
            device="cpu",
            verbose=False
        )[0]

    boxes = []

    for box in result.boxes:

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        class_id = int(box.cls.item())

        boxes.append({
            "class_id": class_id,
            "name": result.names[class_id],
            "score": float(box.conf.item()),

            "rect": (
                x1 + offset_x,
                y1 + offset_y,
                x2 + offset_x,
                y2 + offset_y
            )
        })

    return boxes


# ==========================================
# 4. 객체 상자 겹침 정도 계산 (IoU)
# ==========================================

def calculate_iou(rect_a, rect_b):

    ax1, ay1, ax2, ay2 = rect_a
    bx1, by1, bx2, by2 = rect_b

    overlap_width = max(
        0,
        min(ax2, bx2) - max(ax1, bx1)
    )

    overlap_height = max(
        0,
        min(ay2, by2) - max(ay1, by1)
    )

    intersection = overlap_width * overlap_height

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ==========================================
# 5. 중복 객체 제거
# ==========================================

def remove_duplicates(boxes):

    kept = []

    # 신뢰도가 높은 객체부터 확인합니다.
    sorted_boxes = sorted(
        boxes,
        key=lambda item: item["score"],
        reverse=True
    )

    for box in sorted_boxes:

        duplicate = False

        for other in kept:

            # 서로 같은 종류의 객체인지 확인합니다.
            if box["class_id"] != other["class_id"]:
                continue

            # 상자가 많이 겹치면 중복으로 판단합니다.
            overlap = calculate_iou(
                box["rect"],
                other["rect"]
            )

            if overlap >= DUPLICATE_IOU:
                duplicate = True
                break

        if not duplicate:
            kept.append(box)

    return kept


# ==========================================
# 6. 이미지 4분할 탐지
# ==========================================

def detect_in_tiles(model, model_lock, image, basic_boxes, conf_threshold=CONFIDENCE):

    width, height = image.size

    # 이미지 가운데 부분이 서로 겹치도록 분할합니다.
    x_start = width * 2 // 5
    y_start = height * 2 // 5

    x_ranges = [
        (0, width - x_start),
        (x_start, width)
    ]

    y_ranges = [
        (0, height - y_start),
        (y_start, height)
    ]

    # 전체 이미지에서 탐지한 결과도 포함합니다.
    candidates = basic_boxes.copy()

    # 2 x 2 = 총 4개 영역 탐지
    for top, bottom in y_ranges:

        for left, right in x_ranges:

            tile = image.crop(
                (left, top, right, bottom)
            )

            tile_boxes = detect(
                model,
                model_lock,
                tile,
                offset_x=left,
                offset_y=top,
                conf_threshold=conf_threshold
            )

            candidates.extend(tile_boxes)

    # 중복 탐지 결과 제거
    return remove_duplicates(candidates)


# ==========================================
# 7. 객체 탐지 결과 이미지 그리기
# ==========================================

def draw_boxes(image, boxes):

    preview = image.copy()

    preview.thumbnail((1200, 1200))

    sx = preview.width / image.width
    sy = preview.height / image.height

    draw = ImageDraw.Draw(preview)

    for box in boxes:

        x1, y1, x2, y2 = box["rect"]

        x1 *= sx
        y1 *= sy
        x2 *= sx
        y2 *= sy

        # 객체 탐지 상자 표시
        draw.rectangle(
            (x1, y1, x2, y2),
            outline="#16d37f",
            width=3
        )

        label = (
            f'{box["name"]} '
            f'{box["score"]:.2f}'
        )

        draw.text(
            (x1 + 3, max(0, y1 - 15)),
            label,
            fill="white",
            stroke_width=2,
            stroke_fill="black"
        )

    return preview


# ==========================================
# 8. 객체 개수 자동 집계
# ==========================================

def count_objects(boxes):

    counts = Counter(
        box["name"] for box in boxes
    )

    total_count = len(boxes)

    return total_count, counts


# ==========================================
# 9. 객체 통계 화면
# ==========================================

def show_statistics(boxes, title):

    total_count, class_counts = count_objects(boxes)

    st.subheader(title)

    st.metric(
        label="전체 탐지 객체 수",
        value=f"{total_count}개"
    )

    if total_count == 0:

        st.warning("탐지된 객체가 없습니다.")

        return

    st.markdown("**객체 종류별 개수**")

    # 객체 이름순으로 정렬하여 표시
    for name, count in sorted(class_counts.items()):

        st.write(f"- {name}: **{count}개**")


# ==========================================
# 10. Streamlit 메인 화면
# ==========================================

def main():

    st.set_page_config(
        page_title="YOLO AI 객체 탐지 시스템",
        page_icon="🔍",
        layout="wide"
    )

    # 프로그램 제목
    st.title("🔍 YOLO AI 객체 탐지 시스템")

    st.write(
        "이미지를 업로드하면 AI가 객체를 탐지하고 "
        "종류별 개수를 자동으로 집계합니다."
    )


    st.caption(
        "YOLO11 nano · CPU 추론 · 이미지 4분할 탐지 · "
        "중복 제거 · 객체 자동 집계"
    )

    st.divider()

    # ======================================
    # 11. 이미지 선택 기능 (기존 기능 유지)
    # ======================================

    st.subheader("📷 이미지 선택")

    use_example = st.checkbox(
        "제공 예제 이미지 사용"
    )

    uploaded = st.file_uploader(
        "JPG 또는 PNG 이미지를 업로드하세요.",
        type=["jpg", "jpeg", "png"]
    )

    # 예제 이미지 또는 업로드 이미지 선택
    if use_example:

        image_source = EXAMPLE_IMAGE

    else:

        image_source = uploaded

    if image_source is None:

        st.info(
            "이미지를 업로드하거나 "
            "'제공 예제 이미지 사용'을 선택하세요."
        )

        return

    # 예제 이미지 파일 확인
    if use_example and not EXAMPLE_IMAGE.is_file():

        st.error(
            "예제 이미지가 없습니다. "
            "assets 폴더에 astronaut.png 파일이 있는지 확인하세요."
        )

        return

    # 업로드 파일 크기 확인
    if (
        uploaded is not None
        and not use_example
        and uploaded.size > MAX_IMAGE_SIZE
    ):

        st.warning(
            "실습에서는 10MB 이하의 이미지를 사용하세요."
        )

        return

    # ======================================
    # 11-2. Confidence 기준값 조절 (추가)
    # ======================================
    st.subheader("🎛️ 탐지 기준값 설정")

    confidence = st.slider(
        "Confidence 기준값 설정 (높을수록 확실한 객체만 탐지)",
        min_value=0.10,
        max_value=0.90,
        value=CONFIDENCE,
        step=0.05,
    )

    # ======================================
    # 12. 이미지 불러오기 및 전처리
    # ======================================

    try:

        if use_example:

            image_file = image_source

        else:

            image_file = BytesIO(
                uploaded.getvalue()
            )

        with Image.open(image_file) as source:

            image = ImageOps.exif_transpose(
                source
            ).convert("RGB")

            image.thumbnail((1600, 1600))

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):

        st.error(
            "이미지를 읽지 못했습니다. "
            "정상적인 JPG 또는 PNG 파일을 선택하세요."
        )

        return

    # ======================================
    # 13. 원본 이미지 표시
    # ======================================

    st.subheader("원본 이미지")

    st.image(
        image,
        caption="업로드한 원본 이미지",
        use_container_width=True
    )

    st.divider()

    # ======================================
    # 14. 탐지 시작 버튼 (기존 기능 유지)
    # ======================================

    if not st.button(
        "🚀 객체 탐지 시작",
        type="primary",
        use_container_width=True
    ):

        return

    # 모델 파일 확인
    if not MODEL_PATH.is_file():

        st.error(
            "YOLO 모델 파일이 없습니다. "
            "터미널에서 python prepare_model.py를 실행하세요."
        )

        return

    # ======================================
    # 15. 기본 탐지 + 개선 탐지
    # ======================================

    try:

        with st.spinner(
            "AI가 전체 사진과 분할 영역을 탐지하고 있습니다..."
        ):

            model, model_lock = load_model()

            # 기본 탐지 시간 측정
            basic_start = perf_counter()

            basic_boxes = detect(
                model,
                model_lock,
                image,
                conf_threshold=confidence
            )

            basic_time = (
                perf_counter() - basic_start
            )

            # 4분할 개선 탐지 시간 측정
            improved_start = perf_counter()

            improved_boxes = detect_in_tiles(
                model,
                model_lock,
                image,
                basic_boxes,
                conf_threshold=confidence
            )

            improved_time = (
                perf_counter() - improved_start
            )

            # 전체 처리 시간
            total_improved_time = (
                basic_time + improved_time
            )

        st.success("객체 탐지가 완료되었습니다!")

        st.divider()

        # ==================================
        # 16. 탐지 결과 비교 화면
        # ==================================

        st.header("📊 객체 탐지 결과 비교")

        original_col, basic_col, improved_col = st.columns(3)

        with original_col:

            st.image(
                image,
                caption="① 원본 이미지",
                use_container_width=True
            )

        with basic_col:

            st.image(
                draw_boxes(image, basic_boxes),
                caption="② 기본 YOLO 탐지",
                use_container_width=True
            )

            st.write(
                f"탐지 객체: **{len(basic_boxes)}개**"
            )

            st.write(
                f"실행 시간: **{basic_time:.2f}초**"
            )

        with improved_col:
            result_image = draw_boxes(image, improved_boxes)
            st.image(
                result_image,
                caption="③ 4분할 개선 탐지",
                use_container_width=True
            )

            st.write(
                f"탐지 객체: **{len(improved_boxes)}개**"
            )

            st.write(
                f"전체 실행 시간: **{total_improved_time:.2f}초**"
            )

        st.divider()

        # ==================================
        # 17. 객체 자동 개수 집계
        # ==================================

        st.header("🔢 객체 개수 자동 집계")

        stats_basic, stats_improved = st.columns(2)

        with stats_basic:

            show_statistics(
                basic_boxes,
                "기본 탐지 통계"
            )

        with stats_improved:

            show_statistics(
                improved_boxes,
                "4분할 개선 탐지 통계"
            )

        st.divider()

        # ==================================
        # 18. 탐지 결과 분석
        # ==================================

        st.header("📈 탐지 결과 분석")

        count_difference = (
            len(improved_boxes) - len(basic_boxes)
        )

        metric1, metric2, metric3 = st.columns(3)

        with metric1:

            st.metric(
                "기본 탐지 객체",
                f"{len(basic_boxes)}개"
            )

        with metric2:

            st.metric(
                "개선 탐지 객체",
                f"{len(improved_boxes)}개"
            )

        with metric3:

            st.metric(
                "탐지 개수 차이",
                f"{count_difference:+d}개"
            )

        st.write(
            f"기본 탐지 시간: {basic_time:.2f}초"
        )

        st.write(
            f"개선 탐지 전체 시간: {total_improved_time:.2f}초"
        )

        st.caption(
            "개선 탐지 시간은 기본 탐지와 추가 분할 탐지 시간을 합한 값입니다."
        )

        st.info(
            "분할 탐지는 작은 객체를 추가로 찾는 데 도움을 줄 수 있지만, "
            "항상 더 정확한 결과를 보장하지는 않습니다. "
            "탐지 개수 차이가 실제 정확도 향상을 의미하는 것은 아닙니다."
        )

    except Exception as exc:
        st.error("모델 실행 중 오류가 발생했습니다.")
        st.code(f"{type(exc).__name__}: {exc}")
        result_image = None
    
    st.divider()
    st.caption(
        "YOLO AI 객체 탐지 시스템 | "
        "객체 자동 집계 및 이미지 4분할 탐지 프로젝트"
    )
    return result_image


# 19. 프로그램 실행
if __name__ == "__main__":
    result_image = main()

    buffer = BytesIO()
    if result_image is not None:
        result_image.save(buffer, format="PNG")

    st.download_button(
        label="탐지 결과 이미지 다운로드",
        data=buffer.getvalue(),
        file_name="detection_result.png",
        mime="image/png",
        disabled=(result_image is None),
        on_click="ignore",
    )
