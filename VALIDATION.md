# 기술 검증 기록

검증일: 2026-10-31 (한국 시간)

## 실제 실행 환경

- Linux x86_64, glibc 2.39
- Python 3.12.14
- CPU 추론, GPU 미사용
- Streamlit 1.50.0
- Ultralytics 8.3.218
- Pillow 11.3.0
- NumPy 2.2.6
- PyTorch 2.5.1+cpu / torchvision 0.20.1+cpu
- OpenCV 4.12.0.88 / SciPy 1.16.3 / Matplotlib 3.10.7

`requirements.txt`의 torch/torchvision 버전은 CPU 빌드의 `+cpu` 접미사를 제외한 버전입니다.
README의 공식 CPU 설치 명령을 먼저 실행한 환경을 확인했습니다.
핵심 패키지와 직접 영향을 주는 비전 패키지 버전을 고정했습니다.
모든 전이 의존성의 버전까지 고정한 전체 환경 잠금 파일은 아닙니다.

## 검증 결과

| 확인 항목 | 결과 |
| --- | --- |
| 4개 Python 소스 문법 검사 | 통과 |
| 패키지 의존성 검사 `python -m pip check` | 깨진 요구조건 없음 |
| 공식 모델 다운로드 | 5,613,764 bytes 다운로드 완료 |
| 다운로드 모델 SHA-256 | `MODEL_INFO.md` 기록값과 일치 |
| `python prepare_model.py` 재실행 | 기존 모델의 SHA-256 일치 확인 |
| `python infer.py` 기본 실행 | 실제 CPU 추론 완료, 결과 PNG 저장 |
| 임계값 0.25 | person 0.899, sports ball 0.677, 총 2개 |
| 임계값 0.80 | person 0.899, 총 1개 |
| 흰색 이미지 | 실제 추론 0개 결과와 안내 문구 확인 |
| `app.py` 초기 화면 | Streamlit AppTest 통과 |
| `app.py` 제공 예제 선택·탐지 버튼 | 실제 모델 호출, 성공 메시지 확인 |
| `app.py` 이미지 없는 상태 | 안내 후 종료, 예외 없음 |
| `app.py` 잘못된 이미지 파일 | 오류 안내, 처리되지 않은 예외 없음 |
| `app.py` 모델 파일 없는 상태 | 준비 명령 안내, 처리되지 않은 예외 없음 |
| `app_minimal.py` 초기 화면 | Streamlit AppTest 통과 |
| `app_minimal.py` 업로드 데이터·탐지 버튼 | 업로더를 BytesIO로 대체한 AppTest에서 실제 추론 통과 |
| Streamlit 서버 시작 | 로컬 서버 시작 및 `/_stcore/health` HTTP 200 / `ok` 확인 |

`AppTest`는 Streamlit 요소와 Python 실행 흐름을 확인합니다.
브라우저의 실제 렌더링, 파일 선택 대화상자, Windows GUI를 검증한 결과와는 다릅니다.
예외·0개 결과 검증에서는 메모리 이미지 데이터를 업로더에 전달하는 테스트 대체물을 사용했습니다.

## 실제 결과 파일

- `assets/astronaut.png`: 원본 NASA 사진
- `outputs/result.png`: 기본 실행 결과 (임계값 0.25)
- `outputs/result_conf025.png`: 임계값 0.25 비교 자료
- `outputs/result_conf080.png`: 임계값 0.80 비교 자료

`sports ball` 표시는 헬멧에 대한 오탐입니다.
이 예시는 높은 confidence라도 모델이 틀릴 수 있음을 보여줍니다.
실행 환경이나 패키지가 달라지면 점수의 작은 차이가 발생할 수 있습니다.

## 수업 전에 추가로 확인할 범위

- Windows·macOS에서의 패키지 설치, 브라우저 화면, 파일 업로드 동작
- 실습실 Python 버전과 64비트 여부
- 학교 네트워크의 PyPI/PyTorch/GitHub 다운로드 허용 여부
- 학생 PC에서 첫 추론에 걸리는 시간

현재 환경에서는 Playwright의 Chromium 다운로드가 손상된 아카이브 오류로 실패하여
실제 브라우저 화면 캡처를 만들지 못했습니다.
탐지 결과 PNG는 실제 CPU 모델 실행 결과입니다.

## 공식 문서 확인

- YOLO11 모델과 `yolo11n.pt`: https://docs.ultralytics.com/models/yolo11/
- PIL 입력, `predict()`, `Results`, BGR `plot()`: https://docs.ultralytics.com/modes/predict/
- Streamlit `st.image()`: https://docs.streamlit.io/develop/api-reference/media/st.image
- Streamlit `st.file_uploader()`: https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader
- Streamlit 모델 캐시와 공유 자원의 thread safety: https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource
- Ultralytics 라이선스·기여 안내: https://docs.ultralytics.com/help/contributing/
- NASA 예제 사진: https://scikit-image.org/docs/0.25.x/api/skimage.data.html#skimage.data.astronaut

`result.plot()`은 BGR 배열을 반환하므로 이 예제는 `[:, :, ::-1]`로 RGB로 바꾼 뒤 표시합니다.
`@st.cache_resource`가 공유하는 모델 호출은 `threading.Lock`으로 순서대로 처리합니다.
수업에서는 학생별 로컬 앱을 실행합니다. 동시 접속 서비스 배포는 이번 범위에서 다루지 않습니다.
