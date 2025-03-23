# audit_log_filter.py

import re
import os

# Danh sách các loại sự kiện chắc chắn an toàn
SAFE_EVENT_TYPES = {
    "AVC", "ANOM_PROMISCUOUS", "CONFIG_CHANGE",
    "USER_LOGIN", "USER_LOGOUT", "SERVICE_START", "SERVICE_STOP"
}

# Danh sách tiến trình chắc chắn an toàn (chỉ chạy audit)
SAFE_PROCESSES = {"/sbin/auditctl", "/usr/sbin/auditctl"}

# Biểu thức regex để phát hiện user hợp lệ (không cần kiểm tra)
VALID_USER_PATTERN = re.compile(r"uid=(root|[0-9]{1,4}) gid=")

def is_definitely_safe(log_entry):
    """Kiểm tra log có chắc chắn an toàn 100% không"""
    lines = log_entry.strip().split("\n")

    for line in lines:
        # Nếu type nằm trong danh sách an toàn -> Bỏ qua
        if any(f"type={safe_type}" in line for safe_type in SAFE_EVENT_TYPES):
            return True

        # Nếu là tiến trình audit hợp lệ -> Bỏ qua
        if "type=PROCTITLE" in line and any(proc in line for proc in SAFE_PROCESSES):
            return True

        # Nếu user hợp lệ (root hoặc user local có UID nhỏ) -> Bỏ qua
        if VALID_USER_PATTERN.search(line):
            return True

    return False  # Nếu không khớp bất kỳ điều kiện nào, có thể nguy hiểm

def filter_safe_logs(file_path):
    """Đọc log từ file và lọc bỏ các log chắc chắn an toàn"""
    filtered_logs = []
    current_log = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip() == "----":  # Dấu hiệu bắt đầu một log mới
                if current_log:
                    log_entry = "\n".join(current_log)
                    if not is_definitely_safe(log_entry):  # Giữ lại nếu có rủi ro
                        filtered_logs.append(log_entry)
                    current_log = []
            current_log.append(line.strip())

    return "\n----\n".join(filtered_logs)

def save_filtered_logs(input_file, output_folder):
    """Lọc log và lưu vào file trong thư mục text/"""
    os.makedirs(output_folder, exist_ok=True)  # Đảm bảo thư mục tồn tại
    output_file = os.path.join(output_folder, "filtered_audit_logs.txt")

    filtered_logs = filter_safe_logs(input_file)
    with open(output_file, "w", encoding="utf-8") as log_file:
        log_file.write(filtered_logs)

    return output_file
