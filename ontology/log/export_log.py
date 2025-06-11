import subprocess
import os
import win32evtlog
import xml.etree.ElementTree as ET
from datetime import datetime
import platform
import re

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

def filter_safe_logs_from_string(log_content):
    """Lọc bỏ các log chắc chắn an toàn từ chuỗi log"""
    log_entries = log_content.split("\n----\n")
    filtered_logs = []
    for entry in log_entries:
        if entry.strip() and not is_definitely_safe(entry):
            filtered_logs.append(entry)
    return "\n----\n".join(filtered_logs)

def indent(elem, level=0):
    i = "\n" + level * "  "  # Tạo khoảng trắng cho thụt lề
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
        for elem in elem:
            indent(elem, level + 1)
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
    else:
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = i

def save_sysmon_logs_to_xml(output_file_path):
    # Đường dẫn đến kênh log Sysmon
    channel_path = "Microsoft-Windows-Sysmon/Operational"
    
    # Tạo truy vấn để lấy sự kiện từ kênh Sysmon
    query = win32evtlog.EvtQuery(channel_path, win32evtlog.EvtQueryReverseDirection, "*")
    if not query:
        print("Không thể tạo truy vấn.")
        return

    # Tạo phần tử gốc cho tệp XML
    root = ET.Element("SysmonLogs")
    root.set("extraction_time", datetime.now().isoformat())

    total_logs = 0
    while True:
        # Lấy tối đa 10 sự kiện mỗi lần
        events = win32evtlog.EvtNext(query, 10)
        if not events:
            break  # Không còn sự kiện nào để xử lý
        for event in events:
            xml_str = win32evtlog.EvtRender(event, win32evtlog.EvtRenderEventXml)
            if xml_str:
                event_elem = ET.fromstring(xml_str)
                root.append(event_elem)
                total_logs += 1

    # Lưu cây XML vào tệp
    indent(root)
    tree = ET.ElementTree(root)
    tree.write(output_file_path, encoding="utf-8", xml_declaration=True)
    print(f"Đã lưu {total_logs} log vào {output_file_path}")

def get_raw_logs(since=None, until=None, event_type=None):
    """Lấy log của Linux sử dụng ausearch của auditd"""
    command = ["ausearch"]
    
    if since:
        command += ["-ts", since]
    if until:
        command += ["-te", until]
    if event_type:
        command += ["-m", event_type]
    
    command.append("-i")  
    
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return result.stdout
    except subprocess.CalledProcessError as e:
        print("Lỗi khi trích xuất log:", e)
        return None

if __name__ == "__main__":
    system_name = platform.system()
    if system_name == "Windows":
        output_file = "../log/data/sysmon_logs.xml"
        save_sysmon_logs_to_xml(output_file)
        exit(0)
    elif system_name == "Linux":
        since_input = input("Selecting 'since' value (yesterday, today, this-week, this-month, this-year or typing enter to collect all): ").strip()
        logs = get_raw_logs(since=since_input, event_type="SYSCALL")
        if logs:
            filtered_logs = filter_safe_logs_from_string(logs)
            output_folder = "../log/text"
            output_file = os.path.join(output_folder, "filtered_logs.txt")
            os.makedirs(output_folder, exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as log_file:
                log_file.write(filtered_logs)
            print(f"[✔] Exported filtered log successfully to {output_file}")