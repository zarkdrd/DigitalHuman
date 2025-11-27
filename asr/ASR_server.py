# file: asr_server.py
import asyncio
import websockets
import json
import logging
from funasr import AutoModel
import os
import sys

logger = logging.getLogger(__name__)
logger.setLevel(logging.CRITICAL)

def get_model_path(sub_dir):
    # 自动适配 pyinstaller 打包后的路径或本地路径
    base_path = getattr(sys, '_MEIPASS', os.path.abspath("."))
    return os.path.join(base_path, "model", sub_dir)

class ASRWebSocketServer:
    def __init__(self, host="0.0.0.0", port=10197, ngpu=1):
        self.host = host
        self.port = port
        self.ngpu = ngpu
        self.websocket_users = {}
        self.task_queue = asyncio.Queue()
        self.asr_model = None
        self.server = None   
        
    async def load_model(self):
        print("Loading ASR model...")
        print("加载模型路径：", get_model_path("speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"))
        print("是否存在：", os.path.exists(get_model_path("speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch")))
        self.asr_model = AutoModel(
            model=get_model_path("speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"),
            model_revision=None,
            vad_model=get_model_path("speech_fsmn_vad_zh-cn-16k-common-pytorch"),
            ad_model_revision=None,
            punc_model=get_model_path("punc_ct-transformer_zh-cn-common-vocab272727-pytorch"),
            punc_model_revision=None,
            model_type="offline",
            disable_update=True,
            trust_remote_code=True,       
            local_files_only=True      
        )
        print("Model loaded")

    async def ws_handler(self, websocket, path):
        user_id = id(websocket)
        self.websocket_users[user_id] = websocket
        try:
            async for message in websocket:
                if isinstance(message, str):
                    data = json.loads(message)
                    if 'url' in data:
                        await self.task_queue.put((websocket, data['url']))
        except websockets.exceptions.ConnectionClosed as e:
            logger.info(f"Connection closed: {e.reason}")
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
        finally:
            logger.info(f"Cleaning up connection for user {user_id}")
            if user_id in self.websocket_users:
                del self.websocket_users[user_id]
            await websocket.close()

    async def worker(self):
        while True:
            websocket, url = await self.task_queue.get()
            if websocket.open:
                await self.process_wav_file(websocket, url)
            self.task_queue.task_done()

    async def process_wav_file(self, websocket, url):
        param_dict = {"sentence_timestamp": False}
        try:
            with open("data/hotword.txt", "r", encoding="utf-8") as f:
                hotword = " ".join([line.strip() for line in f])
            param_dict["hotword"] = hotword
            print(f"热词：{hotword}")
        except Exception as e:
            print(f"Hotword loading error: {e}")
            param_dict["hotword"] = ""

        try:
            res = self.asr_model.generate(input=url, is_final=True, **param_dict)
            if res and 'text' in res[0] and websocket.open:
                await websocket.send(res[0]['text'])
        except Exception as e:
            print(f"Error during model.generate: {e}")
        finally:
            if os.path.exists(url):
                os.remove(url)

    async def start(self):
        await self.load_model()
        print(f"Starting WebSocket ASR Server at ws://{self.host}:{self.port}")
        self.server = await websockets.serve(self.ws_handler, self.host, self.port, ping_interval=10)
        await self.worker()

    def run(self):
        asyncio.run(self.start())
