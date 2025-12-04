# main.py
import os
import sys
import time
import psutil
import argparse
import threading
import glob
from datetime import datetime
import asyncio

# 设置环境变量
os.environ['PATH'] += os.pathsep + os.path.join(os.getcwd(), "test", "ovr_lipsync", "ffmpeg", "bin")
os.environ["FUNASR_NO_UPDATE_CHECK"] = "1"

# 引入 applog 并初始化（此调用为非阻塞）
from applog import setup_logging
setup_logging(log_dir="./logs", cleanup_days=7, cleanup_interval_seconds=3600)

from myutils import config_util, util
from asr import ali_nls
from core import wsa_server
from gui import flask_server
from gui.window import MainWindow
from core import content_db
import fay_booter
from scheduler.thread_manager import MyThread
from core.interact import Interact
# from relaymessage import WebSocketRouterServer
from asr.ASR_server import ASRWebSocketServer

# 加载配置
config_util.load_config()

if config_util.start_mode == 'common':
    from PyQt5 import QtGui
    from PyQt5.QtWidgets import QApplication

# 清理 N 天前的日志（如果你还想在启动时同步清理，可以在 applog 中调整，但我保持非阻塞）
def cleanup_logs_startup(log_dir, days=7):
    # 这里保留空实现，避免重复清理
    pass

# 清理 samples
def __clear_samples():
    if not os.path.exists("./samples"):
        os.mkdir("./samples")
    for file_name in os.listdir('./samples'):
        if file_name.startswith('sample-'):
            try:
                os.remove('./samples/' + file_name)
            except Exception:
                pass

# 创建 memory 目录
def __create_memory():
    if not os.path.exists("./memory"):
        os.mkdir("./memory")

# 终止指定端口的进程
def kill_process_by_port(port):
    for conn in psutil.net_connections(kind='inet'):
        if conn.laddr.port == port and conn.pid:
            try:
                proc = psutil.Process(conn.pid)
                proc.terminate()
                proc.wait()
            except Exception:
                pass

# 控制台命令监听
def console_listener():
    while True:
        try:
            text = input()
        except EOFError:
            util.log(1, "控制台已关闭")
            break

        args = text.strip().split(' ')
        if not args or not args[0]:
            continue

        cmd = args[0]

        if cmd == 'help':
            util.log(1, 'in <msg> \t通过控制台交互')
            util.log(1, 'restart \t重启服务')
            util.log(1, 'start \t\t启动服务')
            util.log(1, 'stop \t\t关闭服务')
            util.log(1, 'exit \t\t退出程序')

        elif cmd == 'stop' and fay_booter.is_running():
            fay_booter.stop()

        elif cmd == 'start' and not fay_booter.is_running():
            fay_booter.start()

        elif cmd == 'restart' and fay_booter.is_running():
            fay_booter.stop()
            time.sleep(0.1)
            fay_booter.start()

        elif cmd == 'in' and fay_booter.is_running():
            if len(args) == 1:
                util.log(1, '请输入消息内容！')
            msg = text[3:]
            util.printInfo(3, "控制台", f"控制台: {msg}")
            interact = Interact("console", 1, {'user': 'User', 'msg': msg})
            MyThread(target=fay_booter.feiFei.on_interact, args=[interact]).start()

        elif cmd == 'exit':
            if fay_booter.is_running():
                fay_booter.stop()
                time.sleep(0.1)
                util.log(1, '程序正在退出..')
            ports = [10004, 10002, 10003, 5000, 9001]
            for port in ports:
                kill_process_by_port(port)
            sys.exit(0)
        else:
            util.log(1, '未知命令！使用 "help" 查看帮助.')

# 启动 ASR websocket 服务
def start_asr_server():
    server = ASRWebSocketServer(host="0.0.0.0", port=10197, ngpu=1)
    server.run()

# 启动 Flask 服务
def start_flask_server():
    flask_server.start()

if __name__ == '__main__':
    setup_logging()  # safe to call again (会检测并返回同一实例)

    __clear_samples()
    __create_memory()
    # __clear_logs()  # 已弃用，避免误删正在使用的日志文件

    # 初始化数据库
    contentdb = content_db.new_instance()
    contentdb.init_db()

    # 启动 WebSocket 服务
    ws_server = wsa_server.new_instance(port=10002)
    ws_server.start_server()

    web_ws_server = wsa_server.new_web_instance(port=10003)
    web_ws_server.start_server()

    # 启动 ASR 服务
    if config_util.ASR_mode == "ali":
        ali_nls.start()
    else:
        threading.Thread(target=start_asr_server, daemon=True).start()

    # 启动 Flask HTTP 服务
    threading.Thread(target=start_flask_server, daemon=True).start()

    # 启动控制台命令监听
    util.log(1, '注册命令...')
    MyThread(target=console_listener).start()

    util.log(1, 'restart \t重启服务')
    util.log(1, 'start \t\t启动服务')
    util.log(1, 'stop \t\t关闭服务')
    util.log(1, 'exit \t\t结束程序')
    util.log(1, '使用 "help" 获取帮助.')

    if config_util.start_mode == 'web':
        util.log(1, '请通过浏览器访问 http://127.0.0.1:5000/ 管理您的Fay')

    parser = argparse.ArgumentParser(description="start自启动")
    parser.add_argument('command', nargs='?', default='', help="start")
    parsed_args = parser.parse_args()

    MyThread(target=fay_booter.start).start()

    if config_util.start_mode == 'common':
        app = QApplication(sys.argv)
        app.setWindowIcon(QtGui.QIcon('icon.png'))
        win = MainWindow()
        time.sleep(1)
        win.show()
        app.exit(app.exec_())
    else:
        while True:
            time.sleep(1)
