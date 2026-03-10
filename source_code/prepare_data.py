import shutil
import yaml
from pathlib import Path

# Cấu hình đường dẫn
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
DATASETS_DIR = PROJECT_ROOT / "datasets"
SPLIT_DIR    = DATA_DIR / "split_dataset"

LANGUAGE_CHOICE = "en" 

def load_split_file(path: Path) -> list[str]:
    """Đọc file txt chứa danh sách tên ảnh."""
    names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if name:
                names.append(name)
    return names

def copy_data(split_name: str, file_names: list[str]):
    """Copy ảnh và file txt tương ứng sang thư mục đích."""
    img_src_dir = DATA_DIR / "images"
    lbl_src_dir = DATA_DIR / "labels"
    
    img_dst_dir = DATASETS_DIR / "images" / split_name
    lbl_dst_dir = DATASETS_DIR / "labels" / split_name
    
    # Tạo thư mục nếu chưa có
    img_dst_dir.mkdir(parents=True, exist_ok=True)
    lbl_dst_dir.mkdir(parents=True, exist_ok=True)
    
    count = 0
    for img_name in file_names:
        img_src = img_src_dir / img_name
        lbl_name = img_src.stem + ".txt"
        lbl_src = lbl_src_dir / lbl_name
        
        # Nếu cả ảnh và file txt đều tồn tại thì mới copy
        if img_src.exists() and lbl_src.exists():
            shutil.copy2(img_src, img_dst_dir / img_name)
            shutil.copy2(lbl_src, lbl_dst_dir / lbl_name)
            count += 1
            
    print(f"[{split_name}] Đã copy {count} cặp ảnh và nhãn.")

def update_data_yaml(lang: str = "en"):
    """Tạo hoặc cập nhật file data.yaml dựa trên ngôn ngữ được chọn."""
    yaml_path = PROJECT_ROOT / "data.yaml"
    classes_code_path = DATA_DIR / "classes.txt"
    
    if lang == "en":
        classes_name_path = DATA_DIR / "classes_en.txt"
    elif lang == "vi":
        classes_name_path = DATA_DIR / "classes_vie.txt"
    else:
        print("[-] Ngôn ngữ không hợp lệ. Vui lòng chọn 'en' hoặc 'vi'.")
        return

    try:
        # Đọc danh sách mã và tên
        with open(classes_code_path, "r", encoding="utf-8") as f:
            codes = [line.strip() for line in f if line.strip()]
        with open(classes_name_path, "r", encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]
    except FileNotFoundError as e:
        print(f"[-] Lỗi: Không tìm thấy file {e.filename}")
        return

    if len(codes) != len(names):
        print(f"[-] Lỗi: Số lượng class trong file code ({len(codes)}) và file name ({len(names)}) không khớp!")
        return

    # Khởi tạo dictionary mapping {id: "Code - Name"}
    names_dict = {}
    for i, (code, name) in enumerate(zip(codes, names)):
        names_dict[i] = f"{code} - {name}"

    # Cấu trúc nội dung data.yaml
    yaml_data = {
        "train": "../datasets/images/train",
        "val": "../datasets/images/val",
        "nc": len(codes),
        "names": names_dict
    }

    # Ghi file YAML
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
    
    print(f"[data.yaml] Update file data.yaml with {len(codes)} classes (Language: {lang.upper()}).")

if __name__ == "__main__":
    train_file = SPLIT_DIR / "train_files.txt"
    test_file  = SPLIT_DIR / "test_files.txt"
    
    if not train_file.exists() or not test_file.exists():
        print("Not found train_files.txt or test_files.txt")
    else:
        print("Data")
        
        # 1. Cập nhật data.yaml
        update_data_yaml(lang=LANGUAGE_CHOICE)
        
        # 2. Phân chia dữ liệu
        train_names = load_split_file(train_file)
        test_names  = load_split_file(test_file)
        
        copy_data("train", train_names)
        copy_data("val", test_names)
        print("Hoàn tất!")