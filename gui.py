import tkinter as tk
from tkinter import filedialog
from tkinter import *
from PIL import ImageTk, Image
import numpy as np
from keras.models import load_model
import cv2
import os


# Load mô hình đã huấn luyện
model = load_model(r"D:\triTueNhanTao\TriTueNhanTao\my_model.h5")

# Dictionary ánh xạ lớp với tên biển báo
classes = {
    1: 'Giới hạn tốc độ (20 km/h)',
    2: 'Giới hạn tốc độ (30 km/h)',
    3: 'Giới hạn tốc độ (50 km/h)',
    4: 'Giới hạn tốc độ (60 km/h)',
    5: 'Giới hạn tốc độ (70 km/h)',
    6: 'Giới hạn tốc độ (80 km/h)',
    7: 'Hết giới hạn tốc độ (80 km/h)',
    8: 'Giới hạn tốc độ (100 km/h)',
    9: 'Giới hạn tốc độ (120 km/h)',
    10: 'Cấm vượt',
    11: 'Cấm xe trên 3.5 tấn vượt',
    12: 'Được ưu tiên tại ngã tư',
    13: 'Đường ưu tiên',
    14: 'Nhường đường',
    15: 'Dừng lại (STOP)',
    16: 'Cấm mọi phương tiện',
    17: 'Cấm xe trên 3.5 tấn',
    18: 'Không xác định',
    19: 'Chú ý nguy hiểm',
    20: 'Đường cong nguy hiểm bên trái',
    21: 'Đường cong nguy hiểm bên phải',
    22: 'Đường cong liên tiếp',
    23: 'Đường xóc',
    24: 'Đường trơn trượt',
    25: 'Đường hẹp bên phải',
    26: 'Đang thi công',
    27: 'Có đèn giao thông',
    28: 'Có người đi bộ',
    29: 'Trẻ em băng qua đường',
    30: 'Xe đạp băng qua đường',
    31: 'Cẩn thận băng/tuyết',
    32: 'Động vật hoang dã băng qua',
    33: 'Hết giới hạn tốc độ và cấm vượt',
    34: 'Rẽ phải phía trước',
    35: 'Rẽ trái phía trước',
    36: 'Chỉ được đi thẳng',
    37: 'Đi thẳng hoặc rẽ phải',
    38: 'Đi thẳng hoặc rẽ trái',
    39: 'Đi về bên phải',
    40: 'Đi về bên trái',
    41: 'Bắt buộc đi theo vòng xuyến',
    42: 'Hết cấm vượt',
    43: 'Hết cấm vượt xe trên 3.5 tấn'
}

# Dictionary mô tả biển báo (cắt ngắn trong đoạn này do quá dài, bạn có thể giữ lại như bạn đã viết)
descriptions = {
    1: 'Khi gặp biển báo này phải di chuyển với vận tốc không vượt quá 20 km/h.',
    2: 'Khi gặp biển báo này phải di chuyển với vận tốc không vượt quá 30 km/h.',
    3: 'Khi gặp biển báo này phải di chuyển với vận tốc không vượt quá 50 km/h.',
    4: 'Khi gặp biển báo này phải di chuyển với vận tốc không vượt quá 60 km/h.',
    5: 'Khi gặp biển báo này phải di chuyển với vận tốc không vượt quá 70 km/h.',
    6: 'Khi gặp biển báo này phải di chuyển với vận tốc không vượt quá 80 km/h.',
    7: 'Khi gặp biển báo này hết hiệu lực giới hạn tốc độ 80 km/h.',
    8: 'Khi gặp biển báo này phải di chuyển với vận tốc không vượt quá 100 km/h.',
    9: 'Khi gặp biển báo này phải di chuyển với vận tốc không vượt quá 120 km/h.',
    10: 'Khi gặp biển báo này không được phép vượt.',
    11: 'Khi gặp biển báo này xe trọng tải trên 3.5 tấn cấm vượt vượt.',
    12: 'Biển báo cho biết bạn có quyền ưu tiên đi trước các xe khác tại ngã tư hoặc nơi giao nhau.',
    13: 'Biển báo chỉ dẫn đoạn đường bạn đang đi là đường ưu tiên so với các đường khác cắt ngang.',
    14: 'Biển yêu cầu người lái xe phải nhường đường cho phương tiện khác đang lưu thông.',
    15: 'Biển báo hiệu lệnh dừng lại hoàn toàn trước khi tiếp tục di chuyển, thường tại ngã tư.',
    16: 'Biển cấm tất cả các phương tiện (cơ giới và thô sơ) đi vào đoạn đường này.',
    17: 'Biển cấm các phương tiện có trọng tải lớn hơn 3.5 tấn đi vào khu vực này.',
    18: 'Biển không xác định được loại – có thể do ảnh không rõ hoặc không đúng biển giao thông.',
    19: 'Biển cảnh báo khu vực phía trước có tình huống nguy hiểm, người lái xe cần thận trọng.',
    20: 'Biển cảnh báo phía trước có đoạn đường cong nguy hiểm sang bên trái.',
    21: 'Biển cảnh báo phía trước có đoạn đường cong nguy hiểm sang bên phải.',
    22: 'Biển cảnh báo sắp tới là đoạn đường có nhiều khúc cua liên tiếp.',
    23: 'Biển cảnh báo đoạn đường gồ ghề, có ổ gà hoặc mặt đường không bằng phẳng.',
    24: 'Biển cảnh báo đoạn đường trơn trượt, cần giảm tốc độ và giữ khoảng cách an toàn.',
    25: 'Biển cảnh báo phần đường phía bên phải bị thu hẹp lại – cần chú ý khi đi qua.',
    26: 'Biển cảnh báo đoạn đường phía trước đang thi công, có thể gây cản trở giao thông.',
    27: 'Biển cảnh báo có đèn tín hiệu giao thông phía trước, cần chú ý quan sát.',
    28: 'Biển cảnh báo khu vực phía trước là đường dành cho người đi bộ sang đường.',
    29: 'Biển cảnh báo gần khu vực trường học, trẻ em có thể băng qua đường bất ngờ.',
    30: 'Biển cảnh báo khu vực giao cắt với đường dành cho xe đạp.',
    31: 'Biển cảnh báo đoạn đường có thể bị đóng băng hoặc có tuyết – dễ trơn trượt.',
    32: 'Biển cảnh báo đoạn đường có động vật hoang dã băng qua – cần giảm tốc độ.',
    33: 'Biển báo kết thúc hiệu lực của giới hạn tốc độ và lệnh cấm vượt trước đó.',
    34: 'Biển hiệu lệnh bắt buộc rẽ phải ở phía trước.',
    35: 'Biển hiệu lệnh bắt buộc rẽ trái ở phía trước.',
    36: 'Biển hiệu lệnh bắt buộc chỉ được đi thẳng.',
    37: 'Biển hiệu lệnh chỉ được đi thẳng hoặc rẽ phải.',
    38: 'Biển hiệu lệnh chỉ được đi thẳng hoặc rẽ trái.',
    39: 'Biển hiệu lệnh chỉ được đi về phía bên phải.',
    40: 'Biển hiệu lệnh chỉ được đi về phía bên trái.',
    41: 'Biển hiệu lệnh bắt buộc đi theo hướng vòng xuyến phía trước.',
    42: 'Biển báo hiệu lệnh cấm vượt đã hết hiệu lực – được phép vượt lại.',
    43: 'Biển báo hiệu lệnh cấm xe trên 3.5 tấn vượt đã hết hiệu lực.'
}

# Khởi tạo giao diện
top = tk.Tk()
top.geometry('800x600')
top.title('Nhận dạng biển báo giao thông')
top.configure(background='#ffffff')

# Các nhãn (Label)
label = Label(top, background='#ffffff', font=('arial', 15, 'bold'), fg='#011638')
description_label = Label(top, background='#ffffff', font=('arial', 12), fg='green')
sign_image = Label(top)

# Hàm nhận dạng
def classify(file_path):
    try:
        image = Image.open(file_path)
        image = image.resize((30, 30))
        image = np.array(image)

        # Đảm bảo ảnh có 3 kênh màu RGB
        if image.shape[-1] != 3:
            image = image[..., :3]

        image = np.expand_dims(image, axis=0)

        # Dự đoán
        pred_probabilities = model.predict(image)[0]
        pred = pred_probabilities.argmax(axis=-1)
        sign = classes.get(pred + 1, "Không xác định")
        desc = descriptions.get(pred + 1, "Không có mô tả.")

        print("Dự đoán:", sign)
        print("Mô tả:", desc)

        label.configure(text=sign)
        description_label.configure(text=f"Mô tả: {desc}")
    except Exception as e:
        print("Lỗi khi nhận dạng:", e)
        label.configure(text="Lỗi khi nhận dạng ảnh!", fg='red')
        description_label.configure(text="")

# Hàm upload ảnh và tự nhận dạng
def upload_image():
    try:
        file_path = filedialog.askopenfilename()
        if not file_path:
            return
        uploaded = Image.open(file_path)
        uploaded.thumbnail(((top.winfo_width()/2.25), (top.winfo_height()/2.25)))
        im = ImageTk.PhotoImage(uploaded)

        sign_image.configure(image=im)
        sign_image.image = im
        label.configure(text='Đang nhận dạng...')
        description_label.configure(text='')

        classify(file_path)
    except Exception as e:
        print("Lỗi khi upload ảnh:", e)
        label.configure(text='Không thể nhận ảnh!')
        description_label.configure(text='')

def open_camera():
    try:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Không thể mở camera.")
            return

        cv2.namedWindow("Camera - Nhấn 'c' để chụp, 'q' để thoát")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cv2.imshow("Camera - Nhấn 'c' để chụp, 'q' để thoát", frame)

            key = cv2.waitKey(1)
            if key == ord('c'):
                # Lưu ảnh tạm thời
                img_name = "camera_capture.png"
                cv2.imwrite(img_name, frame)
                print(f"Đã chụp ảnh: {img_name}")

                cap.release()
                cv2.destroyAllWindows()

                # Hiển thị ảnh và nhận dạng
                image = Image.open(img_name)
                image.thumbnail(((top.winfo_width()/2.25), (top.winfo_height()/2.25)))
                im = ImageTk.PhotoImage(image)

                sign_image.configure(image=im)
                sign_image.image = im
                label.configure(text="Đang nhận dạng từ camera...")
                description_label.configure(text="")

                classify(img_name)
                break

            elif key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                break
    except Exception as e:
        print("Lỗi camera:", e)
        label.configure(text='Không thể mở camera!')
        description_label.configure(text='')

# Giao diện chính
btn_frame = Frame(top, bg='white')
btn_frame.pack(side=BOTTOM, pady=20)

upload = Button(btn_frame, text="Tải ảnh lên", command=upload_image, padx=10, pady=5)
upload.configure(background='red', foreground='white', font=('arial', 10, 'bold'))
upload.pack(side=LEFT, padx=10)

camera_btn = Button(btn_frame, text="Mở Camera", command=open_camera, padx=10, pady=5)
camera_btn.configure(background='green', foreground='white', font=('arial', 10, 'bold'))
camera_btn.pack(side=LEFT, padx=10)

# Các thành phần hiển thị
description_label.pack(side=BOTTOM, pady=5)
label.pack(side=BOTTOM, pady=5)
sign_image.pack(side=BOTTOM, expand=True)

heading = Label(top, text="Môn học: Trí tuệ nhân tạo", pady=10, font=('arial', 20, 'bold'))
heading.configure(background='#ffffff', foreground="#191A1C")
heading.pack()

heading1 = Label(top, text="Đề tài: Hệ thống nhận diện biển báo giao thông", pady=10, font=('arial', 15, 'bold'))
heading1.configure(background='#ffffff', foreground='#191A1C')
heading1.pack()

heading2 = Label(top, text="Nhóm Đức Bảo", pady=5, font=('arial', 13, 'bold'))
heading2.configure(background='#ffffff', foreground='#191A1C')
heading2.pack()

heading3 = Label(top, text="------------", pady=5, font=('arial', 13, 'bold'))
heading3.configure(background='#ffffff', foreground='#191A1C')
heading3.pack()


# Frame chứa 2 khung hiển thị
display_frame = Frame(top, bg='white')
display_frame.pack(pady=20, expand=True)

# Khung 1: hiển thị ảnh
image_frame = Frame(display_frame, width=350, height=400, bg='white', relief='solid', bd=1)
image_frame.pack(side=LEFT, padx=20)
image_frame.pack_propagate(False)  # Giữ kích thước cố định

sign_image = Label(image_frame, bg='white')
sign_image.pack(expand=True)

# Khung 2: hiển thị mô tả
text_frame = Frame(display_frame, width=350, height=400, bg='white', relief='solid', bd=1)
text_frame.pack(side=LEFT, padx=20)
text_frame.pack_propagate(False)

label = Label(text_frame, background='#ffffff', font=('arial', 15, 'bold'), fg='#011638', wraplength=320, justify="left")
label.pack(pady=10)

description_label = Label(text_frame, background='#ffffff', font=('arial', 12), fg='green', wraplength=320, justify="left")
description_label.pack(pady=10)


# Bắt đầu vòng lặp giao diện
top.mainloop()

