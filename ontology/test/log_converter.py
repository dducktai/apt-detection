# log_converter.py
 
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

def convert_logs_to_json(input_file, output_folder):
    """Chuyển đổi toàn bộ log thành JSON và lưu vào file"""
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    output_file = os.path.join(output_folder, "filtered_audit_logs.json")
    logs = []
    current_log = []

    with open(input_file, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip() == "----":  # Bắt đầu log mới
                if current_log:
                    log_entry = "\n".join(current_log)
                    logs.append(parse_log_entry(log_entry))
                    current_log = []
            current_log.append(line.strip())

    # Lưu log dưới dạng JSON
    with open(output_file, "w", encoding="utf-8") as json_file:
        json.dump(logs, json_file, indent=4, ensure_ascii=False)

    return output_file
