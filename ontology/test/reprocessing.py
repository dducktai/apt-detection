#reprocessing.py

import audit_log_filter
import log_converter
import os

if __name__ == "__main__":
    input_file = "../log/text/raw_logs.txt"
    text_output_folder = "../log/text"
    json_output_folder = "../log/json"

    # Lọc log từ raw_logs.txt
    filtered_output_file = audit_log_filter.save_filtered_logs(input_file, text_output_folder)
    print(f"[✔] Log sau khi lọc đã được ghi vào {filtered_output_file}")

    # Chuyển log sang JSON
    json_output_file = log_converter.convert_logs_to_json(filtered_output_file, json_output_folder)
    print(f"[✔] Log đã được chuyển đổi thành JSON và lưu tại {json_output_file}")
