from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from utils import VideoProcessor

# --- Configuration ---
WEIGHTS = "runs/detect/traffic_detect_improved/weights/best.pt"
CONF_THRESHOLD = 0.5    # Minimum confidence to show a detection
IOU_THRESHOLD = 0.45    # NMS IoU threshold to reduce duplicate boxes
USE_HALF = True         # FP16 inference for ~2x speed boost

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_SIZE = 20

model = YOLO(WEIGHTS)

def video_process(self, model: YOLO, output_path: str) -> None:
    """Process video frame by frame with tracking for stable detections."""
    self.open_save_video(output_path)
    frame_idx = 0
    
    try:
        font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
    except IOError:
        print(f"[CẢNH BÁO] Không tìm thấy font tại {FONT_PATH}. Đang dùng font mặc định (sẽ bị lỗi tiếng Việt).")
        font = ImageFont.load_default()

    while True:
        ret, frame = self.cap.read()
        if not ret:
            break

        # Use tracking for stable, consistent detections across frames
        result = model.track(
            frame,
            persist=True,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            half=USE_HALF,
        )[0]

        if len(result.boxes) > 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            draw = ImageDraw.Draw(pil_img)

            for xyxy, cls_id, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
                x1, y1, x2, y2 = map(int, xyxy.tolist())
                score = float(conf)
                cls_name = model.names[int(cls_id)]
                label = f"{cls_name} {score:.0%}"

                green = int(255 * score)
                color_rgb = (255 - green, green, 0) # Định dạng RGB của PIL

                draw.rectangle([(x1, y1), (x2, y2)], outline=color_rgb, width=2)

                bbox = draw.textbbox((0, 0), label, font=font)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                draw.rectangle([(x1, y1 - th - 6), (x1 + tw + 4, y1)], fill=color_rgb)

                draw.text((x1 + 2, y1 - th - 4), label, font=font, fill=(255, 255, 255))

            frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        self.out.write(frame)

        frame_idx += 1
        # Progress display
        if self.total_frames:
            percent = (frame_idx / self.total_frames) * 100
            percent_int = min(int(percent / 2), 50)
            bar = "=" * percent_int
            print(f"\r[INFO] Processing: {bar}{percent:5.1f}% ({frame_idx}/{self.total_frames})", end='', flush=True)
        else:
            print(f"\r[INFO] Processed {frame_idx} frames", end='', flush=True)
            
    self.close_save_video()
    print()

VideoProcessor.video_process_w_yolo = video_process

if __name__ == "__main__":
    input_video_path = "video/video1.mp4"
    output_video_path = "video/output_video1.mp4"
    processor = VideoProcessor(input_video_path)
    info = processor.get_info()
    processor.video_process_w_yolo(model, output_video_path)
    print("[INFO] Video processing completed.")