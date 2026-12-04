# 10주차 실습 활동

## 필수 1. 프로젝트 구조 읽기 (3분)

VS Code에서 다음을 확인하고 말로 설명하세요.

- `README.md`: 설치와 실행 방법은 어디에 적혀 있나요?
- `requirements.txt`: `ultralytics`와 `streamlit`은 각각 어떤 역할인가요?
- `app.py`: 이미지 입력, 모델 실행, 결과 출력은 각각 어느 줄인가요?
- `LICENSE`: 이 프로젝트와 사용한 AI 라이브러리의 라이선스는 무엇인가요?

## 필수 2. 웹앱 실행과 이미지 비교 (10분)

1. `python infer.py`를 실행하고 `outputs/result.png`를 여세요.
2. `python -m streamlit run app.py`를 실행하세요.
3. `assets/astronaut.png`를 업로드하고 **탐지 시작**을 누르세요.
4. 본인이 준비한 다른 JPG/PNG 사진으로 바꾸고 다시 탐지하세요.
5. Bounding Box와 클래스 이름을 찾아보세요. 틀리거나 놓친 객체가 있나요?

## 필수 3. 작은 코드 수정 (8분)

1. `python -m streamlit run app_minimal.py`로 짧은 코드 버전을 실행하세요.
2. `app_minimal.py`의 제목을 `우리 팀 AI 이미지 탐지기`로 바꾸세요.
3. `CONFIDENCE = 0.25`를 `CONFIDENCE = 0.80`으로 바꾸고 저장하세요.
4. 같은 이미지를 사용하고 **탐지 시작**을 다시 누르세요.
5. 결과에 남은 객체와 사라진 객체를 비교하고 그 이유를 한 문장으로 적으세요.

같은 입력·같은 모델에서는 임계값을 높였을 때 낮은 점수의 후보를 제외합니다.
두 임계값 사이에 점수가 없으면 표시 결과가 같을 수도 있습니다.
Confidence 점수는 모델의 판단 강도이며, 사진 전체의 정확도나 정답 보장이 아닙니다.

## 선택 1. 탐지 개수 표시 (3분)

`app_minimal.py`에서 `right.image(...)` 다음에 한 줄을 추가하세요.
탐지 버튼의 `if` 안에서 실행되도록 `right.image(...)`와 같은 들여쓰기(공백 8칸)를 유지하세요.
`right.image(...)`와 같은 들여쓰기(공백 8칸)를 사용합니다.

```python
        st.write("탐지된 객체 수:", len(result.boxes))
```

## 선택 2. Confidence 슬라이더 (5분)

`CONFIDENCE = 0.25` 대신 화면에 슬라이더를 만들고, `model.predict()`의 `conf`에 전달하세요.
슬라이더 위치는 `st.set_page_config()`와 제목 다음이며, 탐지 버튼보다 위입니다.

```python
confidence = st.slider("Confidence 임계값", 0.10, 0.90, 0.25, 0.05)
```

`conf=CONFIDENCE`를 `conf=confidence`로 바꿉니다.
`app.py`에도 적용할 때는 하단 안내문에 남아 있는 `CONFIDENCE`도 `confidence`로 바꿉니다.
위젯 변경 시 화면이 다시 실행되므로 버튼을 다시 누르세요.

## 선택 3. 이후 팀 프로젝트 아이디어

- 특정 객체 종류만 남기기
- 탐지 결과 이미지를 다운로드하는 버튼
- 파일을 올리지 않았을 때 안내 문구 개선
- README에 실제 실행 화면과 오류 해결 기록 추가

수업 중 필수 결과물은 웹앱 실행 화면과 임계값 비교 한 문장입니다.
GitHub 업로드, PR 제출, 선택 기능은 이번 2시간의 필수 목표가 아닙니다.
