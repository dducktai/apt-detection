import subprocess
import os
import win32evtlog
import xml.etree.ElementTree as ET
from datetime import datetime
import platform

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
        output_folder = "../log/text"
        output_file = os.path.join(output_folder, "raw_logs.txt")

        # Tạo thư mục nếu chưa tồn tại
        os.makedirs(output_folder, exist_ok=True)

        if logs:
            with open(output_file, "w", encoding="utf-8") as log_file:
                log_file.write(logs)
            print(f"[✔] Exported log successfully to {output_file}")
