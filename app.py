import os
import glob
import urllib.request
import threading
from tkinter import filedialog, messagebox
import customtkinter as ctk
import rawpy
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from pillow_lut import load_cube_file

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

MODEL_DIR = os.path.join(os.getenv("LOCALAPPDATA", "."), "XT3_AI_Retouch", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

GFPGAN_MODEL_PATH = os.path.join(MODEL_DIR, "GFPGANv1.4.onnx")
GFPGAN_URL = "https://huggingface.co/hacksider/deep-live-cam/resolve/main/GFPGANv1.4.onnx"

YUNET_MODEL_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


class GFPGANOnnx:
    """Chạy model AI phục hồi khuôn mặt GFPGAN v1.4 trên GPU NVIDIA GTX 1650"""

    def __init__(self, model_path):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.active_device = self.session.get_providers()[0]

    def enhance_face(self, face_bgr):
        orig_h, orig_w = face_bgr.shape[:2]
        img = cv2.resize(face_bgr, (512, 512), interpolation=cv2.INTER_LANCZOS4)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        img = np.transpose(img, (2, 0, 1))[np.newaxis, :, :, :]

        output = self.session.run(None, {self.input_name: img})[0][0]
        output = np.transpose(output, (1, 2, 0))
        output = np.clip((output * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        output_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

        return cv2.resize(output_bgr, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)


class XT3RetouchApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Fujifilm X-T3 AI RAW Retouch Studio (CUDA GPU)")
        self.geometry("780x610")
        self.resizable(False, False)

        self.input_folder = ""
        self.output_folder = ""
        self.lut_path = ""
        self.is_running = False
        self.gfpgan = None
        self.face_detector = None

        self._build_ui()
        threading.Thread(target=self._init_ai_engine, daemon=True).start()

    def _build_ui(self):
        ctk.CTkLabel(
            self, text="FUJIFILM X-T3 — AI RAW RETOUCH STUDIO", font=("Segoe UI", 20, "bold")
        ).pack(pady=(18, 4))

        self.lbl_gpu = ctk.CTkLabel(
            self, text="Đang khởi tạo AI Engine...", text_color="#F5B041", font=("Segoe UI", 12, "bold")
        )
        self.lbl_gpu.pack(pady=(0, 15))

        folder_frame = ctk.CTkFrame(self)
        folder_frame.pack(fill="x", padx=25, pady=5)

        ctk.CTkButton(folder_frame, text="1. Thư mục ảnh gốc (.RAF)", width=210, command=self.select_input).grid(
            row=0, column=0, padx=15, pady=10
        )
        self.lbl_in = ctk.CTkLabel(folder_frame, text="Chưa chọn thư mục", text_color="#888888", anchor="w")
        self.lbl_in.grid(row=0, column=1, sticky="w")

        ctk.CTkButton(folder_frame, text="2. Thư mục lưu ảnh", width=210, command=self.select_output).grid(
            row=1, column=0, padx=15, pady=10
        )
        self.lbl_out = ctk.CTkLabel(folder_frame, text="Chưa chọn thư mục", text_color="#888888", anchor="w")
        self.lbl_out.grid(row=1, column=1, sticky="w")

        ctk.CTkButton(
            folder_frame, text="3. File màu .CUBE (Tùy chọn)", width=210, fg_color="#3B3B3B", hover_color="#4D4D4D", command=self.select_lut
        ).grid(row=2, column=0, padx=15, pady=10)
        self.lbl_lut = ctk.CTkLabel(folder_frame, text="Mặc định: Màu trong trẻo Fujifilm", text_color="#888888", anchor="w")
        self.lbl_lut.grid(row=2, column=1, sticky="w")

        param_frame = ctk.CTkFrame(self)
        param_frame.pack(fill="x", padx=25, pady=12)

        self.slider_tone = self._add_slider(param_frame, 0, "AI Cân sáng & Cứu vùng tối:", 40)
        self.slider_ai_face = self._add_slider(param_frame, 1, "AI GFPGAN Tái tạo da & mắt:", 65)
        self.slider_denoise = self._add_slider(param_frame, 2, "Khử nhiễu ISO cao (X-Trans):", 30)
        self.slider_lut = self._add_slider(param_frame, 3, "Cường độ áp màu (LUT/Film):", 75)

        self.progress = ctk.CTkProgressBar(self, width=730)
        self.progress.set(0)
        self.progress.pack(pady=(10, 5))

        self.lbl_status = ctk.CTkLabel(self, text="Vui lòng đợi AI Engine sẵn sàng...", text_color="#CCCCCC")
        self.lbl_status.pack(pady=(0, 12))

        self.btn_run = ctk.CTkButton(
            self, text="BẮT ĐẦU RETOUCH HÀNG LOẠT", font=("Segoe UI", 14, "bold"), height=45, width=320, state="disabled", command=self.start_processing
        )
        self.btn_run.pack(pady=5)

    def _add_slider(self, parent, row, label, default_val):
        ctk.CTkLabel(parent, text=label).grid(row=row, column=0, padx=15, pady=9, sticky="w")
        slider = ctk.CTkSlider(parent, from_=0, to=100, width=320)
        slider.set(default_val)
        slider.grid(row=row, column=1, padx=10, pady=9)
        val_lbl = ctk.CTkLabel(parent, text=f"{default_val}%", width=45)
        val_lbl.grid(row=row, column=2, padx=10)
        slider.configure(command=lambda v, l=val_lbl: l.configure(text=f"{int(v)}%"))
        return slider

    def _init_ai_engine(self):
        try:
            if not os.path.exists(YUNET_MODEL_PATH):
                self.after(0, lambda: self.lbl_status.configure(text="Đang tải model nhận diện khuôn mặt YuNet..."))
                urllib.request.urlretrieve(YUNET_URL, YUNET_MODEL_PATH)

            if not os.path.exists(GFPGAN_MODEL_PATH):
                self.after(0, lambda: self.lbl_status.configure(text="Đang tải trọng số AI GFPGAN v1.4 (~330MB) cho lần đầu..."))
                urllib.request.urlretrieve(GFPGAN_URL, GFPGAN_MODEL_PATH)

            self.face_detector = cv2.FaceDetectorYN.create(
                model=YUNET_MODEL_PATH,
                config="",
                input_size=(320, 320),
                score_threshold=0.65,
                nms_threshold=0.3,
                top_k=5000
            )

            self.gfpgan = GFPGANOnnx(GFPGAN_MODEL_PATH)
            is_cuda = "CUDA" in self.gfpgan.active_device
            gpu_text = "GPU NVIDIA CUDA: Đã kích hoạt (Tăng tốc phần cứng)" if is_cuda else "Chế độ CPU (Chưa nhận CUDA Runtime)"
            gpu_color = "#2ECC71" if is_cuda else "#E67E22"

            self.after(0, lambda: self.lbl_gpu.configure(text=gpu_text, text_color=gpu_color))
            self.after(0, lambda: self.lbl_status.configure(text="Sẵn sàng xử lý."))
            self.after(0, lambda: self.btn_run.configure(state="normal"))
        except Exception as e:
            self.after(0, lambda: self.lbl_gpu.configure(text=f"Lỗi tải model AI: {e}", text_color="#E74C3C"))

    def select_input(self):
        p = filedialog.askdirectory(title="Chọn thư mục chứa ảnh .RAF hoặc .JPG")
        if p:
            self.input_folder = p
            self.lbl_in.configure(text=p, text_color="#FFFFFF")

    def select_output(self):
        p = filedialog.askdirectory(title="Chọn thư mục xuất ảnh")
        if p:
            self.output_folder = p
            self.lbl_out.configure(text=p, text_color="#FFFFFF")

    def select_lut(self):
        p = filedialog.askopenfilename(title="Chọn file 3D LUT (.cube)", filetypes=[("Cube LUT", "*.cube")])
        if p:
            self.lut_path = p
            self.lbl_lut.configure(text=os.path.basename(p), text_color="#FFFFFF")

    def start_processing(self):
        if self.is_running:
            return
        if not self.input_folder or not self.output_folder:
            messagebox.showwarning("Thiếu thư mục", "Vui lòng chọn thư mục ảnh gốc và thư mục lưu ảnh!")
            return
        self.is_running = True
        self.btn_run.configure(state="disabled", text="ĐANG CHẠY AI...")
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

    def _denoise(self, img_bgr, strength):
        if strength <= 0:
            return img_bgr
        h_val = 2.0 + (strength * 6.0)
        return cv2.fastNlMeansDenoisingColored(img_bgr, None, h_val, h_val, 7, 21)

    def _ai_tone(self, img_bgr, strength):
        if strength <= 0:
            return img_bgr
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        l_final = cv2.addWeighted(l, 1.0 - strength, l_clahe, strength, 0)
        a = np.clip(a.astype(np.int16) + int(3 * strength), 0, 255).astype(np.uint8)
        b = np.clip(b.astype(np.int16) + int(2 * strength), 0, 255).astype(np.uint8)
        return cv2.cvtColor(cv2.merge((l_final, a, b)), cv2.COLOR_LAB2BGR)

    def _ai_gfpgan_faces(self, img_bgr, strength):
        if strength <= 0 or self.gfpgan is None or self.face_detector is None:
            return img_bgr

        h, w = img_bgr.shape[:2]
        # Thu nhỏ ảnh xuống cạnh dài tối đa 1280px để dò mặt nhanh và chính xác
        scale = min(1.0, 1280.0 / max(h, w))
        det_w, det_h = int(w * scale), int(h * scale)
        small_img = cv2.resize(img_bgr, (det_w, det_h))

        self.face_detector.setInputSize((det_w, det_h))
        _, faces = self.face_detector.detect(small_img)

        if faces is None:
            return img_bgr

        out = img_bgr.copy()
        for face in faces:
            fx, fy, fw, fh = (face[:4] / scale).astype(int)
            pad_w = int(fw * 0.25)
            pad_h = int(fh * 0.28)
            x1 = max(0, fx - pad_w)
            y1 = max(0, fy - pad_h)
            x2 = min(w, fx + fw + pad_w)
            y2 = min(h, fy + fh + int(pad_h * 0.7))

            roi = out[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            enhanced_roi = self.gfpgan.enhance_face(roi)

            rh, rw = roi.shape[:2]
            mask = np.zeros((rh, rw), dtype=np.float32)
            cv2.ellipse(mask, (rw // 2, rh // 2), (int(rw * 0.44), int(rh * 0.46)), 0, 0, 360, 1.0, -1)
            ksize = max(15, (min(rh, rw) // 6) | 1)
            mask = cv2.GaussianBlur(mask, (ksize, ksize), 0)
            mask = np.repeat(mask[:, :, np.newaxis], 3, axis=2) * strength

            out[y1:y2, x1:x2] = (roi * (1.0 - mask) + enhanced_roi * mask).astype(np.uint8)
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
            contrast = 1.0 + (0.07 * strength)
            arr = np.clip((arr - 0.5) * contrast + 0.5, 0, 1)
            arr[:, :, 0] = np.clip(arr[:, :, 0] * (1.0 + 0.015 * strength), 0, 1)
            arr[:, :, 2] = np.clip(arr[:, :, 2] * (1.0 + 0.025 * strength), 0, 1)
            return Image.fromarray((arr * 255).astype(np.uint8))

    def _process_batch(self):
        exts = ("*.raf", "*.RAF", "*.jpg", "*.JPG", "*.jpeg", "*.JPEG")
        files = []
        for e in exts:
            files.extend(glob.glob(os.path.join(self.input_folder, e)))

        if not files:
            self.after(0, lambda: messagebox.showinfo("Trống", "Không tìm thấy file .RAF hoặc .JPG!"))
            self._reset_ui("Không tìm thấy ảnh.")
            return

        tone_str = self.slider_tone.get() / 100.0
        face_str = self.slider_ai_face.get() / 100.0
        denoise_str = self.slider_denoise.get() / 100.0
        lut_str = self.slider_lut.get() / 100.0
        total = len(files)

        for idx, fpath in enumerate(files, 1):
            fname = os.path.splitext(os.path.basename(fpath))[0]
            ext = os.path.splitext(fpath)[1].lower()
            self.after(0, lambda i=idx, n=fname: self.lbl_status.configure(text=f"Đang xử lý ({i}/{total}): {n}..."))

            try:
                img = self._decode_raw(fpath) if ext == ".raf" else cv2.imread(fpath)
                img = self._denoise(img, denoise_str)
                img = self._ai_tone(img, tone_str)
                img = self._ai_gfpgan_faces(img, face_str)
                pil_out = self._apply_color(img, lut_str)

                out_file = os.path.join(self.output_folder, f"{fname}_AI.jpg")
                pil_out.save(out_file, "JPEG", quality=96, subsampling=0)
            except Exception as err:
                print(f"Lỗi {fname}: {err}")

            self.after(0, lambda p=idx / total: self.progress.set(p))

        self._reset_ui(f"Hoàn tất! Đã xử lý {total}/{total} ảnh.")
        self.after(0, lambda: messagebox.showinfo("Hoàn tất", f"Đã xuất xong {total} ảnh độ phân giải gốc!"))

    def _reset_ui(self, msg):
        self.is_running = False
        self.after(0, lambda: self.lbl_status.configure(text=msg))
        self.after(0, lambda: self.btn_run.configure(state="normal", text="BẮT ĐẦU RETOUCH HÀNG LOẠT"))


if __name__ == "__main__":
    app = XT3RetouchApp()
    app.mainloop()
