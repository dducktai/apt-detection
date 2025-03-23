import json
import networkx as nx

def parse_auditd_log(log_file):
    """ Đọc và phân tích log từ auditd """
    events = []
    with open(log_file, 'r') as file:
        for line in file:
            if 'SYSCALL' in line:
                parts = line.split()
                event = {
                    'pid': parts[2],
                    'exe': parts[4],
                    'event_type': 'SYSCALL',
                    'file': parts[-1] if 'name=' in line else None
                }
                events.append(event)
    return events

def parse_sysmon_log(log_file):
    """ Đọc và phân tích log từ Sysmon JSON """
    events = []
    with open(log_file, 'r') as file:
        logs = json.load(file)
        for entry in logs['Events']:
            event = {
                'pid': entry.get('ProcessId', None),
                'exe': entry.get('Image', None),
                'event_type': entry.get('EventType', None),
                'file': entry.get('TargetFilename', None)
            }
            events.append(event)
    return events

def build_provenance_graph(events):
    """ Xây dựng Provenance Graph từ log """
    G = nx.DiGraph()
    for event in events:
        pid, exe, file = event['pid'], event['exe'], event.get('file')
        if pid and exe:
            G.add_node(pid, label='Process', exe=exe)
        if file:
            G.add_node(file, label='File')
            G.add_edge(pid, file, action='accessed')
    return G

def detect_attack_patterns(G):
    """ Phát hiện mẫu tấn công dựa trên MITRE ATT&CK """
    attack_patterns = {
        'T1059': 'Command and Scripting Interpreter',
        'T1566': 'Spearphishing',
        'T1041': 'Exfiltration Over C2'
    }
    detected_attacks = []
    for node in G.nodes:
        if G.nodes[node].get('exe', '').endswith('powershell.exe'):
            detected_attacks.append(('T1059', node))
    return detected_attacks

# Chạy thử nghiệm
log_file = "filtered_audit_log.json"  # Thay bằng đường dẫn thực tế
events = parse_auditd_log(log_file)
G = build_provenance_graph(events)
attacks = detect_attack_patterns(G)
print("Detected Attacks:", attacks)
