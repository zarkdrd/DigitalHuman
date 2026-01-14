import threading
import websocket
import json
import time
import queue
from myutils import util, config_util
from myutils import config_util as cfg

config_util.load_config()

WS_URI = f"ws://{config_util.digitalhumanIP}:{config_util.digitalhumanPort}/ATSDigitalHuman"
ALT_WS_URI = f"ws://{config_util.lanecontrolIP}:{config_util.lanecontrolPort}"

command_queue = queue.Queue()
ws_clients = {"main": None, "alt": None}
ws_lock = threading.Lock()

def connect(name, uri):
    """尝试建立物理连接"""
    try:
        # 设置超时，防止重连时把监控线程卡死
        ws = websocket.create_connection(uri, timeout=3)
        with ws_lock:
            ws_clients[name] = ws
        util.printInfo(1, name, '重连成功！')
        return True
    except Exception:
        with ws_lock:
            ws_clients[name] = None
        return False

def is_connected(name):
    """通过 Ping 帧探测连接真实状态"""
    with ws_lock:
        ws = ws_clients.get(name)
    
    if ws is None:
        return False
    
    try:
        # 发送协议层 Ping（不依赖业务逻辑）
        ws.ping()
        return True
    except:
        # 只要 Ping 不通，说明 TCP 链路已断
        with ws_lock:
            ws_clients[name] = None
        util.printInfo(1, name, '连接失败，将会尝试重新连接！')
        return False

def monitor_worker():
    """【主动守护者】"""
    while True:
        # 依次巡检数字人和卡机
        if not is_connected("main"):
            connect("main", WS_URI)
            
        if not is_connected("alt"):
            connect("alt", ALT_WS_URI)
            
        time.sleep(5) # 每 5 秒巡检

def build_command_data(cmd_type, param1, param2, param3, param4):
    """根据类型构建 JSON 数据包 (保持不变)"""
    timestamp = time.time()
    if cmd_type == "anim":
        return {"sign": "actionRequest", "anim": param1, "text": param2, "volume": param3, "speed": param4}
    elif cmd_type == "textshow":
        return {"sign": "textToShow", "text": (param1 if param1 != 0 else ""), "location": param2}
    elif cmd_type == "voicebroadcast":
        return {"command": "broadcast_voice", "content": param1, "volume": param2, "timestamp": timestamp}
    else:
        return {
            "command": cmd_type, 
            "timestamp": timestamp,
            "param1": param1,
            "param2": param2,
            "param3": param3
        }

def send_command(cmd_type, param1=None, param2=None, param3=None, param4=None):
    """外部调用接口"""
    command_queue.put((cmd_type, param1, param2, param3, param4))

def command_worker():
    """发送线程：此时连接由 Monitor 保证大概率是活的"""
    while True:
        cmd_info = command_queue.get()
        cmd_type, p1, p2, p3, p4 = cmd_info
        
        # 路由选择逻辑
        dynamic_alt_cmds = [item[0] for item in config_util.system_config.items('SpecialFunc')] if config_util.system_config.has_section('SpecialFunc') else []
        all_alt = set(dynamic_alt_cmds) | {"cardout", "help", "temporarysign", "testalt"}
        name = "alt" if cmd_type in all_alt else "main"

        # 如果 Monitor 还没来得及重连，这里最后兜底一次
        if not is_connected(name):
            connect(name, ALT_WS_URI if name == "alt" else WS_URI)

        ws = ws_clients.get(name)
        if ws:
            try:
                with ws_lock:
                    ws.send(json.dumps(build_command_data(cmd_type, p1, p2, p3, p4)))
            except Exception as e:
                print(f"[{name}] 发送失败: {e}")
                with ws_lock: ws_clients[name] = None
        
        command_queue.task_done()

# 启动两个后台线程
threading.Thread(target=monitor_worker, daemon=True).start()
threading.Thread(target=command_worker, daemon=True).start()