import asyncio
import websockets
import json
from myutils import util, config_util

config_util.load_config()
FW_WS_PORT = config_util.forwarding_serverPort

class WebSocketBroadcastServer:
    def __init__(self, host='0.0.0.0', port=FW_WS_PORT):
        self.host = host
        self.port = port
        self.connected_clients = set()
        self.server = None
        self.loop = asyncio.get_event_loop()

    async def handler(self, websocket, path):
        self.connected_clients.add(websocket)
        print(f"[Connect] 新客户端连接，当前连接数: {len(self.connected_clients)}")
        try:
            async for message in websocket:
                print(f"[Broadcast] 收到消息: {message}")
                await self.broadcast(message, websocket)
        except Exception as e:
            print(f"[Handler] 客户端连接异常: {e}")
        finally:
            self.connected_clients.remove(websocket)
            print(f"[Disconnect] 客户端断开，当前连接数: {len(self.connected_clients)}")

    async def broadcast(self, message, sender):
        dead_clients = set()
        for client in self.connected_clients:
            if client == sender:
                continue  # 不发给自己
            try:
                await client.send(message)
                print(f"[Broadcast] 发送给客户端成功")
            except Exception as e:
                print(f"[Broadcast] 发送失败，准备移除: {e}")
                dead_clients.add(client)
        self.connected_clients -= dead_clients

    async def ping_clients(self):
        while True:
            await asyncio.sleep(20)
            for client in list(self.connected_clients):
                try:
                    pong_waiter = await client.ping()
                    await asyncio.wait_for(pong_waiter, timeout=10)
                except Exception as e:
                    print(f"[Ping] 客户端掉线: {e}")
                    self.connected_clients.remove(client)

    def start(self):
        print(f"WebSocket 广播服务器启动中: ws://{self.host}:{self.port}")
        self.server = websockets.serve(
            self.handler,
            self.host,
            self.port,
            ping_interval=None
        )
        self.loop.run_until_complete(self.server)
        self.loop.create_task(self.ping_clients())
        self.loop.run_forever()

    def stop(self):
        if self.server:
            self.server.ws_server.close()
            self.loop.stop()
            print("WebSocket 广播服务器已停止")
