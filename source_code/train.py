from ultralytics import YOLO


def train_model():
    """Train an improved traffic sign detection model."""
    model = YOLO('yolo11s.pt')  # Upgraded from yolo11n for better accuracy

    results = model.train(
        data='data.yaml',
        epochs=150,              
        patience=15,             # Early stopping
        imgsz=640,
        device=0,
        batch=16,
        workers=4,
        name='traffic_detect_improved',

        hsv_h=0.015,            # Hue: signs have specific colors, keep variation small
        hsv_s=0.7,              # Saturation: handle faded/weathered signs
        hsv_v=0.4,              # Brightness: handle shadows, night, sun glare
        degrees=10,             # Small rotation (signs are mostly upright)
        translate=0.1,          # Translation variation
        scale=0.5,              # Scale variation (near/far signs)
        mosaic=1.0,             # Mosaic augmentation
        mixup=0.1,              # Light mixup
        erasing=0.2,            # Random erasing (simulate partial occlusion)
    )
    return results


def resume_training():
    path_to_last_checkpoint = 'runs/detect/traffic_detect_improved/weights/last.pt'

    try:
        model = YOLO(path_to_last_checkpoint)
        results = model.train(resume=True)
        return results
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file tại {path_to_last_checkpoint}")
        print("Vui lòng kiểm tra lại folder 'runs/detect/...' để tìm đúng file last.pt")


if __name__ == '__main__':
    train_model()