import audit_log_filter
import os
import json
import re

def parse_log_entry(log_entry):
    """Chuyển đổi một log entry thành dict"""
    log_dict = {}
    lines = log_entry.strip().split("\n")

    for line in lines:
        match = re.match(r"type=(\S+) msg=audit\(([\d/:\. ]+):(\d+)\) : (.+)", line)
        if match:
            log_type, timestamp, event_id, details = match.groups()
            log_dict.setdefault("type", []).append(log_type)
            log_dict["timestamp"] = timestamp
            log_dict["event_id"] = event_id

            # Chia nhỏ thông tin chi tiết
            attributes = details.split()
            for attr in attributes:
                key_value = attr.split("=", 1)
                if len(key_value) == 2:
                    key, value = key_value
                    log_dict[key] = value

    return log_dict

def process_logs(input_file, output_file):
    """Lọc log và chuyển thành JSON"""
    os.makedirs(os.path.dirname(output_file), exist_ok=True)  # Đảm bảo thư mục tồn tại

    filtered_logs = []
    current_log = []

    with open(input_file, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip() == "----":  # Bắt đầu log mới
                if current_log:
                    log_entry = "\n".join(current_log)
                    if not audit_log_filter.is_definitely_safe(log_entry):  # Chỉ giữ log có nguy cơ
                        filtered_logs.append(parse_log_entry(log_entry))
                    current_log = []
            current_log.append(line.strip())

    # Lưu log dạng JSON
    with open(output_file, "w", encoding="utf-8") as json_file:
        json.dump(filtered_logs, json_file, indent=4, ensure_ascii=False)

    return output_file

if __name__ == "__main__":
    input_file = "../log/text/raw_logs.txt"
    output_file = "../log/json/filtered_audit_logs.json"

    if not os.path.exists(input_file):
        print(f"[❌] File {input_file} không tồn tại. Hãy kiểm tra lại đường dẫn!")
    else:
        json_output = process_logs(input_file, output_file)
        print(f"[✔] Log đã được lọc và chuyển thành JSON tại {json_output}")
