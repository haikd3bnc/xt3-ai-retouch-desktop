import os
import sys
import glob
import threading
from tkinter import filedialog, messagebox
import customtkinter as ctk
import rawpy
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image
from pillow_lut import load_cube_file

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


def resource_path(relative_path):
    """Lấy đường dẫn tài nguyên khi chạy cả bằng Python lẫn file .exe"""
    base_path = getattr(sys, "_MEIPASS", os.path.abspath("."))
    return os.path.join(base_path, relative_path)


class XT3RetouchApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Fujifilm X-T3 AI RAW Retouch Studio")
        self.geometry("760x560")
        self.resizable(False, False)

        self.input_folder = ""
        self.output_folder = ""
        self.lut_path = ""
        self.is_running = False

        # Khởi tạo AI nhận diện khuôn mặt
        self.mp_face = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        )

        self._build_ui()

    def _build_ui(self):
        # Header
        header = ctk.CTkLabel(
            self, text="FUJIFILM X-T3 — AI RAW RETOUCH & COLOR", font=("Segoe UI", 20, "bold")
        )
        header.pack(pady=(20, 5))

        sub = ctk.CTkLabel(
            self,
            text="Xử lý hàng loạt file .RAF / .JPG • AI Cân sáng • Làm mịn da giữ khối • 3D LUT",
            text_color="#A0A0A0",
        )
        sub.pack(pady=(0, 20))

        # Frame chọn thư mục
        folder_frame = ctk.CTkFrame(self)
        folder_frame.pack(fill="x", padx=25, pady=5)

        self.btn_in = ctk.CTkButton(folder_frame, text="1. Chọn thư mục ảnh gốc (.RAF)", width=210, command=self.select_input)
        self.btn_in.grid(row=0, column=0, padx=15, pady=12)
        self.lbl_in = ctk.CTkLabel(folder_frame, text="Chưa chọn thư mục", text_color="#888888", anchor="w")
        self.lbl_in.grid(row=0, column=1, sticky="w")

        self.btn_out = ctk.CTkButton(folder_frame, text="2. Chọn thư mục lưu ảnh", width=210, command=self.select_output)
        self.btn_out.grid(row=1, column=0, padx=15, pady=12)
        self.lbl_out = ctk.CTkLabel(folder_frame, text="Chưa chọn thư mục", text_color="#888888", anchor="w")
        self.lbl_out.grid(row=1, column=1, sticky="w")

        self.btn_lut = ctk.CTkButton(
            folder_frame, text="3. Chọn file màu .CUBE (Tùy chọn)", width=210, fg_color="#3B3B3B", hover_color="#4D4D4D", command=self.select_lut
        )
        self.btn_lut.grid(row=2, column=0, padx=15, pady=12)
        self.lbl_lut = ctk.CTkLabel(folder_frame, text="Mặc định: Tông màu trong trẻo Fuji", text_color="#888888", anchor="w")
        self.lbl_lut.grid(row=2, column=1, sticky="w")

        # Frame thông số AI
        param_frame = ctk.CTkFrame(self)
        param_frame.pack(fill="x", padx=25, pady=15)

        # Thanh trượt AI Cân sáng
        ctk.CTkLabel(param_frame, text="AI Cân sáng & Cứu vùng tối:").grid(row=0, column=0, padx=15, pady=10, sticky="w")
        self.slider_tone = ctk.CTkSlider(param_frame, from_=0, to=100, width=320)
        self.slider_tone.set(40)
        self.slider_tone.grid(row=0, column=1, padx=10, pady=10)
        self.lbl_tone_val = ctk.CTkLabel(param_frame, text="40%")
        self.lbl_tone_val.grid(row=0, column=2, padx=10)
        self.slider_tone.configure(command=lambda v: self.lbl_tone_val.configure(text=f"{int(v)}%"))

        # Thanh trượt AI Mịn da
        ctk.CTkLabel(param_frame, text="AI Làm mịn da khuôn mặt:").grid(row=1, column=0, padx=15, pady=10, sticky="w")
        self.slider_skin = ctk.CTkSlider(param_frame, from_=0, to=100, width=320)
        self.slider_skin.set(55)
        self.slider_skin.grid(row=1, column=1, padx=10, pady=10)
        self.lbl_skin_val = ctk.CTkLabel(param_frame, text="55%")
        self.lbl_skin_val.grid(row=1, column=2, padx=10)
        self.slider_skin.configure(command=lambda v: self.lbl_skin_val.configure(text=f"{int(v)}%"))

        # Thanh trượt Cường độ màu LUT
        ctk.CTkLabel(param_frame, text="Cường độ áp màu (LUT/Film):").grid(row=2, column=0, padx=15, pady=10, sticky="w")
        self.slider_lut = ctk.CTkSlider(param_frame, from_=0, to=100, width=320)
        self.slider_lut.set(75)
        self.slider_lut.grid(row=2, column=1, padx=10, pady=10)
        self.lbl_lut_val = ctk.CTkLabel(param_frame, text="75%")
        self.lbl_lut_val.grid(row=2, column=2, padx=10)
        self.slider_lut.configure(command=lambda v: self.lbl_lut_val.configure(text=f"{int(v)}%"))

        # Progress bar & Status
        self.progress = ctk.CTkProgressBar(self, width=710)
        self.progress.set(0)
        self.progress.pack(pady=(10, 5))

        self.lbl_status = ctk.CTkLabel(self, text="Sẵn sàng xử lý.", text_color="#CCCCCC")
        self.lbl_status.pack(pady=(0, 15))

        # Nút chạy
        self.btn_run = ctk.CTkButton(
            self, text="BẮT ĐẦU RETOUCH HÀNG LOẠT", font=("Segoe UI", 14, "bold"), height=45, width=300, command=self.start_processing
        )
        self.btn_run.pack(pady=5)

    def select_input(self):
        path = filedialog.askdirectory(title="Chọn thư mục chứa ảnh .RAF hoặc .JPG")
        if path:
            self.input_folder = path
            self.lbl_in.configure(text=path, text_color="#FFFFFF")

    def select_output(self):
        path = filedialog.askdirectory(title="Chọn thư mục xuất ảnh")
        if path:
            self.output_folder = path
            self.lbl_out.configure(text=path, text_color="#FFFFFF")

    def select_lut(self):
        path = filedialog.askopenfilename(title="Chọn file 3D LUT (.cube)", filetypes=[("Cube LUT", "*.cube")])
        if path:
            self.lut_path = path
            self.lbl_lut.configure(text=os.path.basename(path), text_color="#FFFFFF")

    def start_processing(self):
        if self.is_running:
            return
        if not self.input_folder or not self.output_folder:
            messagebox.showwarning("Thiếu thông tin", "Vui lòng chọn cả thư mục ảnh gốc và thư mục lưu ảnh!")
            return

        self.is_running = True
        self.btn_run.configure(state="disabled", text="ĐANG XỬ LÝ...")
        threading.Thread(target=self._process_batch, daemon=True).start()

    def _decode_raw(self, filepath):
        with rawpy.imread(filepath) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=8,
                demosaic_algorithm=rawpy.DemosaicAlgorithm.DHT,
                highlight_mode=rawpy.HighlightMode.ReconstructDefault,
            )
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def _ai_tone(self, img_bgr, strength):
        if strength <= 0:
            return img_bgr
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        l_final = cv2.addWeighted(l, 1.0 - strength, l_clahe, strength, 0)
        # Tăng nhẹ độ hồng hào tự nhiên
        a = np.clip(a.astype(np.int16) + int(3 * strength), 0, 255).astype(np.uint8)
        b = np.clip(b.astype(np.int16) + int(2 * strength), 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.merge((l_final, a, b)), cv2.COLOR_LAB2BGR)

    def _ai_skin(self, img_bgr, strength):
        if strength <= 0:
            return img_bgr
        h, w, _ = img_bgr.shape
        results = self.mp_face.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        if not results.detections:
            return img_bgr

        out = img_bgr.copy()
        for det in results.detections:
            bbox = det.location_data.relative_bounding_box
            x1 = max(0, int((bbox.xmin - 0.05) * w))
            y1 = max(0, int((bbox.ymin - 0.08) * h))
            x2 = min(w, int((bbox.xmin + bbox.width + 0.05) * w))
            y2 = min(h, int((bbox.ymin + bbox.height + 0.05) * h))

            roi = out[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            smooth = cv2.bilateralFilter(roi, d=9, sigmaColor=50, sigmaSpace=50)
            ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
            mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
            mask = cv2.GaussianBlur(mask, (15, 15), 0) / 255.0
            mask = np.repeat(mask[:, :, np.newaxis], 3, axis=2) * strength

            out[y1:y2, x1:x2] = (roi * (1.0 - mask) + smooth * mask).astype(np.uint8)
        return out

    def _apply_color(self, img_bgr, strength):
        pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        if strength <= 0:
            return pil_img

        if self.lut_path and os.path.exists(self.lut_path):
            lut = load_cube_file(self.lut_path)
            graded = pil_img.filter(lut)
            return Image.blend(pil_img, graded, alpha=strength)
        else:
            arr = np.array(pil_img, dtype=np.float32) / 255.0
            contrast = 1.0 + (0.08 * strength)
            arr = np.clip((arr - 0.5) * contrast + 0.5, 0, 1)
            arr[:, :, 0] = np.clip(arr[:, :, 0] * (1.0 + 0.015 * strength), 0, 1)
            arr[:, :, 2] = np.clip(arr[:, :, 2] * (1.0 + 0.025 * strength), 0, 1)
            return Image.fromarray((arr * 255).astype(np.uint8))

    def _sharpen(self, pil_img):
        bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        blur = cv2.GaussianBlur(bgr, (0, 0), 1.4)
        sharp = cv2.addWeighted(bgr, 1.22, blur, -0.22, 0)
        return Image.fromarray(cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB))

    def _process_batch(self):
        exts = ("*.raf", "*.RAF", "*.jpg", "*.JPG", "*.jpeg", "*.JPEG")
        files = []
        for e in exts:
            files.extend(glob.glob(os.path.join(self.input_folder, e)))

        if not files:
            self.after(0, lambda: messagebox.showinfo("Trống", "Không tìm thấy file .RAF hoặc .JPG nào trong thư mục!"))
            self._reset_ui("Không tìm thấy ảnh.")
            return

        tone_str = self.slider_tone.get() / 100.0
        skin_str = self.slider_skin.get() / 100.0
        lut_str = self.slider_lut.get() / 100.0
        total = len(files)

        for idx, fpath in enumerate(files, 1):
            fname = os.path.splitext(os.path.basename(fpath))[0]
            ext = os.path.splitext(fpath)[1].lower()
            self.after(0, lambda i=idx, n=fname: self.lbl_status.configure(text=f"Đang xử lý ({i}/{total}): {n}..."))

            try:
                img = self._decode_raw(fpath) if ext == ".raf" else cv2.imread(fpath)
                img = self._ai_tone(img, tone_str)
                img = self._ai_skin(img, skin_str)
                pil_out = self._apply_color(img, lut_str)
                pil_out = self._sharpen(pil_out)

                out_file = os.path.join(self.output_folder, f"{fname}_AI.jpg")
                pil_out.save(out_file, "JPEG", quality=96, subsampling=0)
            except Exception as err:
                print(f"Lỗi file {fname}: {err}")

            self.after(0, lambda p=idx / total: self.progress.set(p))

        self._reset_ui(f"Hoàn tất! Đã xử lý {total}/{total} ảnh.")
        self.after(0, lambda: messagebox.showinfo("Thành công", f"Đã xuất xong {total} ảnh chất lượng cao!"))

    def _reset_ui(self, msg):
        self.is_running = False
        self.after(0, lambda: self.lbl_status.configure(text=msg))
        self.after(0, lambda: self.btn_run.configure(state="normal", text="BẮT ĐẦU RETOUCH HÀNG LOẠT"))


if __name__ == "__main__":
    app = XT3RetouchApp()
    app.mainloop()
