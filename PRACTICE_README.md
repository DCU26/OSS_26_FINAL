# 10주차: YOLO와 Streamlit 이미지 객체 탐지

「오픈소스소프트웨어개발및활용」: 사전 학습된 YOLO11 nano 모델로 이미지 속 객체를 탐지하고 웹에서 비교

## 수업 전 준비

- Python **3.11 또는 3.12**와 VS Code를 준비하세요.(https://www.python.org/downloads/release/python-3119/)
- 가상 환경 구축:
  - 터미널에서 py -3.11 -m venv .venv
  - ctrl + shift + p -> Python: Select Interpreter(3.11.9 선택)
  - 가상 환경 실행: .venv\Scripts\activate.bat
- 이 ZIP을 `C:\oss\week10_yolo`처럼 찾기 쉬운 폴더에 **압축 해제**하세요.
- VS Code의 **File → Open Folder**에서 압축 해제한 프로젝트 폴더를 여세요.

## 1. Python 확인

```bash
python --version
```

Python 3.11.x 또는 3.12.x인지 확인합니다.

## 2. 필요한 라이브러리 설치

Windows와 Linux에서 GPU 없이 사용할 CPU용 PyTorch를 먼저 설치합니다.
명령 끝까지 한 줄로 입력하세요. 다운로드에 수 분이 걸릴 수 있습니다.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -c "import streamlit, ultralytics; print('설치 확인')"
```

`python -m pip`는 현재 Python에 패키지를 설치합니다.
`-r requirements.txt`는 파일에 적힌 패키지와 버전을 읽어 설치합니다.
`pip check`는 설치된 패키지의 의존성 충돌을 확인합니다.

## 3. 모델 준비

```bash
python prepare_model.py
```

공식 배포처에서 약 5.4 MiB의 `yolo11n.pt`를 `models` 폴더에 내려받습니다.
완료 시 **모델 준비 완료**와 SHA-256 검증 메시지가 나옵니다.
한 번 준비하면 이후 이미지 탐지는 모델 다운로드 없이 로컬 PC에서 실행합니다.

## 4. Python에서 먼저 실행

```bash
python infer.py
```

`assets/astronaut.png`를 탐지하고 `outputs/result.png`에 저장합니다.
출력된 탐지 개수와 클래스 이름을 확인하고 결과 이미지를 여세요.

다른 파일 또는 임계값을 지정할 수도 있습니다.

```bash
python infer.py "내사진.jpg" --conf 0.80
```

## 5. Streamlit 웹앱 실행

```bash
python -m streamlit run app.py
```

- `assets/astronaut.png`를 업로드하거나 **제공 예제 이미지 사용**을 선택하세요.
- **탐지 시작**을 누르고 원본과 결과를 비교하세요.
- 위젯을 바꾸면 화면이 다시 실행됩니다. 결과를 보려면 버튼을 다시 누르세요.
- 종료하려면 터미널에서 **Ctrl+C**를 누르세요.

## 코드 읽기용 짧은 버전

```bash
python -m streamlit run app_minimal.py
```

`app_minimal.py`는 요약본 코드입니다.
이미지를 업로드하는 기본 동작은 같지만 파일 검사와 예제 선택 UI는 생략했습니다.
처음에는 완성본 `app.py`로 전체 동작을 확인하고,
필수 코드 수정 활동은 짧은 **`app_minimal.py`**에서 진행합니다.
`Lock`과 캐시 함수는 제가 제공한 코드입니다. 이번에는 모델을 재사용하고
동시에 두 번 실행하지 않게 돕는다는 역할만 이해하면 됩니다.

## 파일 구성

| 파일                     | 역할                                     |
| ------------------------ | ---------------------------------------- |
| `README.md`              | 설치·실행·오류 해결 안내                 |
| `requirements.txt`       | 필요한 패키지와 수업용 고정 버전         |
| `app.py`                 | 완성된 Streamlit 객체 탐지 웹앱          |
| `app_minimal.py`         | 강의에서 읽는 짧은 핵심 코드             |
| `infer.py`               | Streamlit 없이 먼저 실행하는 탐지 코드   |
| `prepare_model.py`       | 공식 모델 다운로드와 SHA-256 검증        |
| `EXERCISES.md`           | 필수 수정 활동과 선택 도전 과제          |
| `MODEL_INFO.md`          | 모델·이미지 출처와 라이선스 안내         |
| `THIRD_PARTY_NOTICES.md` | 사용한 외부 라이브러리의 출처와 라이선스 |
| `CONTRIBUTING.md`        | 수정 전후 확인과 이후 협업 안내          |
| `LICENSE`                | 교육용 예제 코드의 AGPL-3.0 전문         |
| `assets/astronaut.png`   | NASA public-domain 예제 사진             |
| `models/`                | 준비한 모델 파일을 놓는 폴더             |
| `outputs/`               | Python 실행 결과 이미지 저장 위치        |
