import json
import re

def load_audit_logs(file_path):
    """ Đọc dữ liệu audit log từ file JSON """
    with open(file_path, 'r') as f:
        return json.load(f)

def determine_node_type(node_type, attributes):
    """ Xác định node_type dựa trên quy tắc """
    if node_type == "process":
        exe = attributes.get("exe", "")
        if "/lib/" in exe or "/usr/lib/" in exe:
            return "lib_process"
        elif "/bin/" in exe or "/usr/bin/" in exe:
            return "programs_process"
        elif attributes.get("uid") is not None:
            return "user_process"
        elif "/boot/" in exe:
            return "boot_process"
        elif "/sbin/" in exe or "/usr/sbin/" in exe:
            return "sbin_process"
        elif "/dev/" in exe:
            return "dev_process"
        elif "/etc/" in exe:
            return "etc_process"
        elif "/opt/" in exe:
            return "opt_process"
        elif "/usr/" in exe:
            return "usr_process"
        elif attributes.get("uid") == 0:
            return "system_process"
        return "process"
    
    elif node_type == "file":
        name = attributes.get("name", "")
        if "/sbin/" in name or "/usr/sbin/" in name:
            return "sbin_file"
        elif "/bin/" in name or "/usr/bin/" in name: 
            return "programs_file"
        elif "/boot/" in name:
            return "boot_file"
        elif "/lib/" in name or "/usr/lib/" in name:
            return "lib_file"
        elif "/dev/" in name:
            return "dev_file"
        elif "/etc/" in name:
            return "etc_file"
        elif "/var/tmp/malware" in name:
            return "combined_file"
        elif "/opt/" in name:
            return "opt_file"
        elif "/usr/" in name:
            return "usr_file"
        elif attributes.get("uid") == 0:
            return "system_file"
        elif attributes.get("uid"):
            try:
                uid = int(attributes["uid"])
                if uid >= 1000:
                    return "user_file"
            except ValueError:
                pass
        return "file"
    elif node_type == "network":
        name = attributes.get("saddr", "").lower()
        syscall = attributes.get("syscall", "")
        daddr = attributes.get("daddr", "")
        
        if any(keyword in name for keyword in [".com", ".net", ".org", ".io", ".vn"]):
            return "domain"
        elif re.match(r'\d+\.\d+\.\d+\.\d+', name) or re.match(r'\d+\.\d+\.\d+\.\d+', daddr):
            return "ip_address"
        elif "http://" in name or "https://" in name:
            return "url"
        elif syscall in ["sendto", "recvfrom"]:
            return "session"
        elif syscall in ["connect", "accept"]:
            return "connection"
        return "network"

def parse_logs_to_ontology(logs):
    """ Chuyển đổi audit logs thành ontology với nodes và edges """
    nodes = {}
    edges = []
    
    for log in logs:
        if not log:
            continue
        
        subject_id = log.get("exe")
        object_id = log.get("name")
        operation = log.get("syscall", "unknown")
        timestamp = log.get("timestamp")
        
        if subject_id and subject_id not in nodes:
            node_type = determine_node_type("process", log)
            nodes[subject_id] = {
                "node_type": node_type,
                "name": subject_id,
                "ctag": None if node_type not in ["file"] else None,
                "ttag": None
            }
        
        if object_id and object_id not in nodes:
            node_type = determine_node_type("file", log)
            nodes[object_id] = {
                "node_type": node_type,
                "name": object_id,
                "ctag": None if node_type not in ["file"] else None,
                "ttag": None
            }
        
        if "saddr" in log or "daddr" in log:
            network_id = log.get("saddr", "") or log.get("daddr", "")
            if network_id and network_id not in nodes:
                node_type = determine_node_type("network", log)
                nodes[network_id] = {
                    "node_type": node_type,
                    "name": network_id,
                    "ctag": None,  # Không có ctag cho network
                    "ttag": None
                }
        
        if subject_id and object_id:
            edges.append({
                "subject": subject_id,
                "object": object_id,
                "operation": operation,
                "timestamp": timestamp,
                "ttag": None
            })
    
    return list(nodes.values()), edges