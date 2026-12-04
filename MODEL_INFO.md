# 모델 및 이미지 출처

## YOLO11 nano

- 파일명: `models/yolo11n.pt`
- 모델 제공: Ultralytics
- 공식 설명: https://docs.ultralytics.com/models/yolo11/
- 공식 배포 URL: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
- 크기: 5,613,764 bytes
- SHA-256: `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`
- COCO 사전 학습 객체 탐지 모델, 80개 클래스
- CPU에서 사전 학습 모델을 불러와 추론합니다. 학습 코드와 학습 데이터는 포함하지 않습니다.
- 이 수업은 YOLO11 nano로 버전을 통일합니다. 최신 모델이라는 뜻은 아닙니다.
- Ultralytics는 소프트웨어와 모델에 AGPL-3.0 및 별도 Enterprise 라이선스를 안내합니다.
  수업에서 사용한다고 라이선스 조건이 사라지는 것은 아닙니다.
  https://docs.ultralytics.com/help/contributing/

## 예제 이미지

- `assets/astronaut.png`: NASA의 우주비행사 Eileen Collins 사진
- 원본 출처: NASA Great Images, https://flic.kr/p/r9qvLn
- 파일 경로 출처: scikit-image 0.25.2 배포본의 `skimage/data/astronaut.png`
- 저작권 상태: scikit-image 공식 문서에 public domain / no known copyright restrictions로 안내
- 근거: https://scikit-image.org/docs/0.25.x/api/skimage.data.html#skimage.data.astronaut
- 원본 크기: 512 × 512 RGB

`outputs/result.png`가 있으면 같은 이미지에 모델이 출력한 사각형과 라벨을 표시한 결과입니다.
탐지 라벨은 실제 인물의 신원 인식 결과가 아닙니다. 이 모델은 `person`과 같은 객체 종류를 예측합니다.

## 예제 소스코드

이 교육용 예제의 Python 소스와 문서는 AGPL-3.0-or-later로 제공합니다.
전체 라이선스 전문은 `LICENSE`에 있습니다. 외부 패키지와 예제 이미지의 권리는 각 권리자에게 있습니다.
