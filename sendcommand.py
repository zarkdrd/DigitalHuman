# sendcommand_daemon.py
import threading
import websocket
import json
import time
import queue
from myutils import util, config_util
from myutils import config_util as cfg

# 加载配置
config_util.load_config()

# 默认目标 WebSocket（数字人）
WS_HOST = config_util.digitalhumanIP 
WS_PORT = config_util.digitalhumanPort    
WS_PATH = "/ATSDigitalHuman"
WS_URI = f"ws://{WS_HOST}:{WS_PORT}{WS_PATH}"

# 备用目标 WebSocket（卡口设备等）——你可以替换成目标地址
ALT_WS_HOST = config_util.lanecontrolIP
ALT_WS_PORT = config_util.lanecontrolPort
ALT_WS_URI = f"ws://{ALT_WS_HOST}:{ALT_WS_PORT}"

# 命令队列
command_queue = queue.Queue()
ws_clients = {"main": None, "alt": None}
ws_lock = threading.Lock()

# 连接指定 WebSocket
def connect(name, uri):
    try:
        ws = websocket.create_connection(uri, timeout=5)
        ws_clients[name] = ws
        print(f"[WebSocket] Connected to {uri} as {name}")
    except Exception as e:
        print(f"[WebSocket] Connection failed ({name}): {e}")
        ws_clients[name] = None

# 构造命令数据
def build_command_data(cmd_type, param1, param2, param3, param4):
    timestamp = time.time()
    if cmd_type == "cardout":
        return {"command": "cardout", "timestamp": timestamp}
    elif cmd_type == "help":
        return {"command": "help", "timestamp": timestamp}
    elif cmd_type == "print":
        return {"command": "print", "timestamp": timestamp}
    elif cmd_type == "temporarysign":
        return {"command": "temporarysign", "timestamp": timestamp}
    elif cmd_type == "cardrefund":
        return {"command": "cardrefund", "timestamp": timestamp}
    elif cmd_type == "anim":
        return {"sign": "actionRequest", "anim": param1, "text": param2, "volume": param3, "speed": param4}
    elif cmd_type == "voicebroadcast":
        return {"command": "broadcast_voice", "content": param1, "volume": param2, "timestamp": timestamp}
    elif cmd_type == "textshow":
        if param1 != 0:  # 如果param1不为0
            return {"sign": "textToShow", "text": param1, "location": param2}
        else:  # 如果param1为0
            return {"sign": "textToShow", "text": "", "location": param2}
    else:
        return {
            "command": "custom_command",
            "type": cmd_type,
            "param1": param1,
            "param2": param2,
            "param3": param3,
            "timestamp": timestamp
        }

# 外部调用接口
def send_command(cmd_type, param1=None, param2=None, param3=None, param4=None):
    command_queue.put((cmd_type, param1, param2, param3, param4))

# 后台线程
def command_worker():
    reconnect_interval = 3
    alt_cmds = {"cardout", "help", "print", "temporarysign", "cardrefund"}

    while True:
        cmd_type, param1, param2, param3, param4 = command_queue.get()
        data = build_command_data(cmd_type, param1, param2, param3, param4)
        json_data = json.dumps(data)

        # 判断目标地址
        if cmd_type in alt_cmds:
            name = "alt"
            uri = ALT_WS_URI
        else:
            name = "main"
            uri = WS_URI

        # 确保连接可用
        if ws_clients[name] is None:
            connect(name, uri)

        try:
            with ws_lock:
                if ws_clients[name]:
                    print(f"[Client:{name}] Sending: {json_data}")
                    ws_clients[name].send(json_data)
        except Exception as e:
            print(f"[Client:{name}] Failed to send: {e}")
            ws_clients[name] = None
            time.sleep(reconnect_interval)

# 启动后台线程
worker_thread = threading.Thread(target=command_worker, daemon=True)
worker_thread.start()

print(f"[sendcommand] Ready. Main: {WS_URI}, Alt: {ALT_WS_URI}")
