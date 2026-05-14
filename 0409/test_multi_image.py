from keras.models import load_model  # TensorFlow is required for Keras to work
from PIL import Image, ImageOps  # Install pillow instead of PIL
import numpy as np  #수학과 관련된 라이브러리 np라고 약칭
import os   #운영체제와 관련된 라이브러리
import cv2  #OpenCV 라이브러리
import glob

#소스와 같은 경로로 설정하기
print("경로", os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 숫자의 과학적 표기를(e^32...) 하지 않는다(0.312315 방식으로 보겠다.)
np.set_printoptions(suppress=True)

# 케라스 모델 업로드
model = load_model("keras_Model.h5", compile=False)

# 레이블을 읽기모드로 줄단위로 읽어온다
class_names = open("labels.txt", "r").readlines()

# shape=(1, 224, 224, 3) 그림 하나를 224*224사이즈, 3(RGB)
# 배열형태로 저장할 수 있는 공간(data)을 만든다
data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

# 특정 폴더에 저장된 이미지의 이름을 모두 읽어오자
# 이미지 확장자만 찾자
valid_extension = ('jpg','png')
image_files = []    #이미지 이름을 저장할 빈 리스트

for f in glob.glob("imgs\\*"):
    if f.lower().endswith(valid_extension):
        print(f)
        image_files.append(f)

if not image_files:
    print("폴더에 이미지 파일이 없습니다.")
    exit()

# 반복작업
for file_name in image_files:

    # 이미지를 읽어와서 RGB형태로 바꾼다
    image = Image.open(file_name).convert("RGB")

    # 읽은 이미지를 224*224 사이즈로 fit(맞춘다)
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    # 이미지를 넘파이에서 계산하는 단위의 배열형태로 바꾼다
    image_array = np.asarray(image)

    # 이미지를 정규화한다.
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

    # 정규화된 이미지 배열을 미리 만들어둔 공간(data)에 저장.
    data[0] = normalized_image_array

    # 지금까지 한 모든 단계가 "전처리" 단계

    # 지금부터는 예측하는 단계
    prediction = model.predict(data) #0 76%, 1 21%, 2 5%
    index = np.argmax(prediction)   #가장 최대값 0 76, index=0;
    class_name = class_names[index] #0 Scissors
    confidence_score = prediction[0][index] #76%

    # Print prediction and confidence score
    print("Class:", class_name[2:].strip(), end="")
    print("Confidence Score:", confidence_score)

    # OpenCV를 활용하여 화면에 표시하기
    display_image = cv2.cvtColor(np.array(image),cv2.COLOR_RGB2BGR)

    cv2.putText(display_image, class_name[2:].strip + str(confidence_score), (60,122), cv2.FONT_HERSHEY_COMPLEX,1,(255,0,0),2)
    cv2.imshow("Image" , display_image)
    key = cv2.waitKey(0)
    if key == ord('q') or key == 27:
        break
cv2.destroyAllWindows()