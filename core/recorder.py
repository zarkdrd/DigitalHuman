import audioop
import math
import time
import threading
from abc import abstractmethod
from queue import Queue

from asr.ali_nls import ALiNls
from asr.funasr import FunASR
from core import wsa_server
from scheduler.thread_manager import MyThread
from myutils import util
from myutils import config_util as cfg
import numpy as np
import tempfile
import wave
from core import fay_core
from core import interact
from myutils import config_util, util
from fei_manager import get_feifei_instance
from core.fay_core import auto_play_lock
from sendcommand import send_command
# 加载配置
config_util.load_config()
# 麦克风启动时间 (秒)
_ATTACK = float(config_util.voice_attack)
# 麦克风释放时间 (秒)
_RELEASE = float(config_util.voice_release)
# “唤醒后等待用户说话”超时时间 (秒)，30 秒没有语音则重置唤醒状态
_WAKEUP_TIMEOUT = int(config_util.voice_wakeuptime)
# 机器人播音期间屏蔽拾音的时间窗口 (秒)，只屏蔽刚开始的短暂时间
_BLOCK_AFTER_SPEAK_START = float(config_util.voice_aftertime)
# 前置词触发允许前面的字数
_WAKEWORDS = int(config_util.wakewords)


class Recorder:

    def __init__(self, fay_instance):
        self.__fay = get_feifei_instance()  # 获取 FeiFei 单例
        self.__running = True
        self.__processing = False
        self.__history_level = []
        self.__history_data = []
        self.__dynamic_threshold = float(config_util.voice_dynamicthreshold)

        self.__MAX_LEVEL = 25000
        self.__MAX_BLOCK = 100
        
        # 新增最小固定阈值，默认10%音量
        try:
            self.__min_volume_threshold = float(config_util.voice_minvolumethreshold)
        except Exception:
            self.__min_volume_threshold = 0.1
        # Edit by xszyou in 20230516: 增加本地 asr
        self.ASRMode = cfg.ASR_mode
        self.__aLiNls = None
        self.is_awake = False
        self.wakeup_matched = False

        # 只用一个固定的 30 秒定时器来管理“唤醒后没语音就重置”的逻辑
        if cfg.config['source']['wake_word_enabled']:
            self.timer = threading.Timer(_WAKEUP_TIMEOUT, self.reset_wakeup_status)

        self.username = 'User'  # 默认用户，子类实现时会重写
        self.channels = 1
        self.sample_rate = 16000
        self.is_reading = False
        self.stream = None

        # 用来控制 WebSocket 通知的最小间隔
        self.__last_ws_notify_time = 0
        self.__ws_notify_interval = 0.5  # 最小通知间隔（秒）
        self.__ws_notify_thread = None

        # 记录 fay 播音刚开始的时刻，用于屏蔽拾音的短暂窗口
        self.__fay_speaking_start_time = 0

    def asrclient(self):
        if self.ASRMode == "ali":
            asrcli = ALiNls(self.username)
        elif self.ASRMode == "funasr" or self.ASRMode == "sensevoice":
            asrcli = FunASR(self.username)
        return asrcli

    def save_buffer_to_file(self, buffer):
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir="cache_data")
        wf = wave.open(temp_file.name, 'wb')
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(buffer)
        wf.close()
        return temp_file.name

    def __get_history_average(self, number):
        total = 0
        num = 0
        for i in range(len(self.__history_level) - 1, -1, -1):
            level = self.__history_level[i]
            total += level
            num += 1
            if num >= number:
                break
        if num == 0:
            return 0
        return total / num

    def __get_history_percentage(self, number):
        avg = self.__get_history_average(number)
        return (avg / self.__MAX_LEVEL) * 1.05 + 0.02

    def reset_wakeup_status(self):
        """
        超过 30 秒都没有识别到用户后，就调用此方法，恢复到“待唤醒”模式
        """
        self.wakeup_matched = False
        with auto_play_lock:
            self.__fay.can_auto_play = True
        util.printInfo(1, self.username, "[Recorder] 30秒超时无语音，重置为待唤醒模式")
        # 如果定时器已经执行，这里不需要再次 cancel
        # 如果需要下一次唤醒，再由 on_speaking 或唤醒识别时重新启动定时器

    def __waitingResult(self, iat: asrclient, audio_data):
        self.__processing = True
        start_time = time.time()
        tm = time.time()

        # 如果是 FunASR 或 SenseVoice，就先把 buffer 存文件再发
        if self.ASRMode == "funasr" or self.ASRMode == "sensevoice":
            file_url = self.save_buffer_to_file(audio_data)
            self.__aLiNls.send_url(file_url)

        # 等待结果返回，最多等 1 秒
        while not iat.done and time.time() - start_time < 1:
            time.sleep(0.01)

        text = iat.finalResults
        util.printInfo(1, self.username, "语音处理完成！ 耗时: {} ms".format(math.floor((time.time() - tm) * 1000)))
        print(text)

        if len(text) > 0:
            # 如果开启了唤醒词
            if cfg.config['source']['wake_word_enabled']:
                # ========== 普通唤醒模式 ==========
                if cfg.config['source']['wake_word_type'] == 'common':

                    # 如果还没唤醒，就判断唤醒词
                    if not self.wakeup_matched:
                        wake_word = cfg.config['source']['wake_word']
                        wake_word_list = wake_word.split(',')
                        wake_up = False
                        for word in wake_word_list:
                            if word in text:
                                wake_up = True
                                break
                        if wake_up:
                            # 找到唤醒词
                            util.printInfo(1, self.username, "唤醒成功！")
                            # 通知前端“唤醒成功”
                            if wsa_server.get_web_instance().is_connected(self.username):
                                wsa_server.get_web_instance().add_cmd({
                                    "panelMsg": "唤醒成功！",
                                    "Username": self.username,
                                    'robot': f'{cfg.fay_url}/robot/Listening.jpg'
                                })
                            if wsa_server.get_instance().is_connected(self.username):
                                content = {
                                    'Topic': 'human',
                                    'Data': {'Key': 'log', 'Value': "唤醒成功！"},
                                    'Username': self.username,
                                    'robot': f'{cfg.fay_url}/robot/Listening.jpg'
                                }
                                wsa_server.get_instance().add_cmd(content)

                            self.wakeup_matched = True
                            with fay_core.auto_play_lock:
                                fay_core.can_auto_play = False

                            # 在唤醒成功后，立刻启动 30 秒超时定时器
                            # （如果之前有，则先取消，然后重建）
                            try:
                                self.timer.cancel()
                            except Exception:
                                pass
                            self.timer = threading.Timer(_WAKEUP_TIMEOUT, self.reset_wakeup_status)
                            self.timer.start()

                            # 记录机器人刚开始播音的时刻，用于短暂屏蔽拾音（见 __record）
                            self.__fay_speaking_start_time = time.time()

                            # 触发机器人应答“在呢，你说？”
                            # intt = interact.Interact("auto_play", 2, {'user': self.username, 'text': "在呢，你说？"})
                            # self.__fay.on_interact(intt)
                            send_command("anim", 1, "在呢，您说", 50)
                            send_command("textshow", ["正在聆听中...","    您请讲    "], 1)
                            # 此时不再进行本轮语音的 on_speaking；直接 return
                            self.__processing = False
                            return
                        else:
                            # 尚未唤醒
                            util.printInfo(1, self.username, "[!] 待唤醒！")
                            if wsa_server.get_web_instance().is_connected(self.username):
                                wsa_server.get_web_instance().add_cmd({
                                    "panelMsg": "[!] 待唤醒！",
                                    "Username": self.username,
                                    'robot': f'{cfg.fay_url}/robot/Normal.jpg'
                                })
                            if wsa_server.get_instance().is_connected(self.username):
                                content = {
                                    'Topic': 'human',
                                    'Data': {'Key': 'log', 'Value': "[!] 待唤醒！"},
                                    'Username': self.username,
                                    'robot': f'{cfg.fay_url}/robot/Normal.jpg'
                                }
                                wsa_server.get_instance().add_cmd(content)
                            self.__processing = False
                            return

                    # 如果已经唤醒了，就把这句话当成“用户唤醒后的问题”来处理
                    else:
                        # 取消之前的 30 秒超时定时器，准备重置新一轮 30 秒计时
                        try:
                            self.timer.cancel()
                        except Exception:
                            pass

                        # 先把本次用户提问交给 on_speaking
                        self.on_speaking(text)
                        self.__processing = False
                        # send_command("textshow", ["  请稍等  ","我正在思考..."], 1)
                        # 处理完用户提问后，重新启动 30 秒超时计时
                        self.timer = threading.Timer(_WAKEUP_TIMEOUT, self.reset_wakeup_status)
                        self.timer.start()

                        # 记录机器人播音刚开始的时刻，触发 __record 中短暂屏蔽
                        self.__fay_speaking_start_time = time.time()

                        return

                # ========== 前置唤醒模式 ==========
                elif cfg.config['source']['wake_word_type'] == 'front':
                    wake_word = cfg.config['source']['wake_word']
                    wake_word_list = wake_word.split(',')
                    wake_up = False
                    wake_up_word = ""
                    max_prefix_len = _WAKEWORDS  # 在前20个字内检测唤醒词

                    for word in wake_word_list:
                        idx = text.find(word)
                        # 检查唤醒词是否出现在前20个字符内
                        if idx != -1 and idx <= max_prefix_len:
                            wake_up_word = word
                            wake_up = True
                            break

                    if wake_up:
                        util.printInfo(1, self.username, f"检测到前置唤醒词：{wake_up_word}")
                        if wsa_server.get_web_instance().is_connected(self.username):
                            wsa_server.get_web_instance().add_cmd({
                                "panelMsg": "唤醒成功！",
                                "Username": self.username,
                                'robot': f'{cfg.fay_url}/robot/Listening.jpg'
                            })
                        if wsa_server.get_instance().is_connected(self.username):
                            content = {
                                'Topic': 'human',
                                'Data': {'Key': 'log', 'Value': "唤醒成功！"},
                                'Username': self.username,
                                'robot': f'{cfg.fay_url}/robot/Listening.jpg'
                            }
                            wsa_server.get_instance().add_cmd(content)

                        self.wakeup_matched = True
                        with fay_core.auto_play_lock:
                            fay_core.can_auto_play = False

                        # 启动30秒超时定时器
                        try:
                            self.timer.cancel()
                        except Exception:
                            pass
                        self.timer = threading.Timer(_WAKEUP_TIMEOUT, self.reset_wakeup_status)
                        self.timer.start()

                        # 记录机器人播音开始时刻
                        self.__fay_speaking_start_time = time.time()

                        # 取出唤醒词后面的内容
                        idx = text.find(wake_up_word)
                        question = text[idx + len(wake_up_word):].lstrip()

                        self.__fay.sound_query = Queue()
                        time.sleep(0.3)

                        # 直接把 question 当成用户提问
                        self.on_speaking(question)
                        self.__processing = False

                        # 重新启动 30 秒超时计时
                        try:
                            self.timer.cancel()
                        except Exception:
                            pass
                        self.timer = threading.Timer(_WAKEUP_TIMEOUT, self.reset_wakeup_status)
                        self.timer.start()

                        return
                    else:
                        util.printInfo(1, self.username, "[!] 待唤醒！")
                        if wsa_server.get_web_instance().is_connected(self.username):
                            wsa_server.get_web_instance().add_cmd({
                                "panelMsg": "[!] 待唤醒！",
                                "Username": self.username,
                                'robot': f'{cfg.fay_url}/robot/Normal.jpg'
                            })
                        if wsa_server.get_instance().is_connected(self.username):
                            content = {
                                'Topic': 'human',
                                'Data': {'Key': 'log', 'Value': "[!] 待唤醒！"},
                                'Username': self.username,
                                'robot': f'{cfg.fay_url}/robot/Normal.jpg'
                            }
                            wsa_server.get_instance().add_cmd(content)
                        self.__processing = False
                        return


            # ========== 非唤醒模式（直接识别） ==========
            self.on_speaking(text)
            self.__processing = False

        else:
            # 识别到空结果
            self.__processing = False
            util.printInfo(1, self.username, "[!] 语音未检测到内容！")
            self.__dynamic_threshold = self.__get_history_percentage(30)
            if wsa_server.get_web_instance().is_connected(self.username):
                wsa_server.get_web_instance().add_cmd({
                    "panelMsg": "",
                    'Username': self.username,
                    'robot': f'{cfg.fay_url}/robot/Normal.jpg'
                })
            if wsa_server.get_instance().is_connected(self.username):
                content = {
                    'Topic': 'human',
                    'Data': {'Key': 'log', 'Value': ""},
                    'Username': self.username,
                    'robot': f'{cfg.fay_url}/robot/Normal.jpg'
                }
                wsa_server.get_instance().add_cmd(content)

    def __record(self):
        try:
            stream = self.get_stream()  # 通过此方法的阻塞来让程序往下执行
        except Exception as e:
            print(e)
            util.printInfo(1, self.username, "请检查设备是否有误，再重新启动!")
            return

        isSpeaking = False
        last_mute_time = time.time()       # 用户上次说话完的时刻，用于 VAD 的开始判断
        last_speaking_time = time.time()    # 用户上次说话的时刻，用于 VAD 的结束判断
        data = None
        concatenated_audio = bytearray()
        audio_data_list = []

        while self.__running:
            try:
                cfg.load_config()
                record = cfg.config['source']['record']
                # 如果没有开启录音，并且不是远程音频就跳过
                if not record['enabled'] and not self.is_remote():
                    time.sleep(1)
                    continue

                self.is_reading = True
                data = stream.read(1024, exception_on_overflow=False)
                self.is_reading = False
            except Exception as e:
                data = None
                print(e)
                util.log(1, "请检查录音设备是否有误，再重新启动!")
                self.__running = False

            if not data:
                continue

            # 判断是否可以拾音，不可以就直接丢弃
            can_listen = True
            # print("speaking状态是:", self.__fay.speaking)
            # ========== 优化：机器人播音期间只屏蔽前0.2秒，后面依然允许用户打断 ==========
            # if cfg.config['source']['wake_word_enabled']:
            #     if cfg.config['source']['wake_word_type'] == 'common' and self.wakeup_matched:
            #         # 机器人刚开始播音的 0.2 秒内屏蔽；之后就允许监听用户
            #         if self.__fay.speaking and (time.time() - self.__fay_speaking_start_time) < _BLOCK_AFTER_SPEAK_START:
            #             can_listen = False
            #     # 前置唤醒时，只要已唤醒且机器人正在播音，就屏蔽掉（因为此时用户已经在 on_speaking 中把问题给出，没必要播音打断）
            #     if cfg.config['source']['wake_word_type'] == 'front' and self.wakeup_matched and self.__fay.speaking:
            #         can_listen = False
            # else:
                # 如果未开启唤醒词模式，但此时机器人正在说话，也可视情况决定是否屏蔽
            if self.__fay.speaking:
                can_listen = False

            if not can_listen:
                data = None
                continue

            # ========== 音量检测 & VAD ==========
            level = audioop.rms(data, 2)
            if len(self.__history_data) >= 10:
                self.__history_data.pop(0)
            if len(self.__history_level) >= 500:
                self.__history_level.pop(0)

            self.__history_data.append(data)
            self.__history_level.append(level)

            percentage = level / self.__MAX_LEVEL
            history_percentage = self.__get_history_percentage(30)
            if history_percentage > self.__dynamic_threshold:
                self.__dynamic_threshold += (history_percentage - self.__dynamic_threshold) * 0.0025
            elif history_percentage < self.__dynamic_threshold:
                self.__dynamic_threshold += (history_percentage - self.__dynamic_threshold) * 1
            # 如果还没说话，则用最小固定阈值过滤无效音
            if not isSpeaking and percentage < self.__min_volume_threshold:
                continue
            try:
                # 用户正在说话，激活拾音
                if percentage > self.__dynamic_threshold:
                    last_speaking_time = time.time()

                    # 如果上一次识别已经结束，且满足声学触发条件
                    if not self.__processing and not isSpeaking and time.time() - last_mute_time > _ATTACK:
                        isSpeaking = True
                        util.printInfo(1, self.username, "聆听中...")
                        self.__notify_listening_status()

                        concatenated_audio.clear()
                        self.__aLiNls = self.asrclient()
                        task_id = self.__aLiNls.start()
                        while not self.__aLiNls.started:
                            time.sleep(0.01)

                        # 先把激活前的缓存数据发给 ASR
                        for i in range(len(self.__history_data) - 1):
                            buf = self.__history_data[i]
                            processed = self.__process_audio_data(buf, self.channels)
                            audio_data_list.append(processed)
                            if self.ASRMode == "ali":
                                self.__aLiNls.send(processed.tobytes())
                            else:
                                concatenated_audio.extend(processed.tobytes())
                        self.__history_data.clear()

                else:
                    # 用户已经停止说话
                    last_mute_time = time.time()
                    if isSpeaking:
                        if time.time() - last_speaking_time > _RELEASE:
                            isSpeaking = False
                            self.__aLiNls.end()
                            util.printInfo(1, self.username, "语音处理中...")

                            mono_data = self.__concatenate_audio_data(audio_data_list)
                            self.__waitingResult(self.__aLiNls, mono_data)
                            self.__save_audio_to_wav(mono_data, self.sample_rate, "cache_data/input.wav")
                            audio_data_list = []

                # 如果当前正在拾音，把实时数据送给 ASR
                if isSpeaking:
                    processed = self.__process_audio_data(data, self.channels)
                    audio_data_list.append(processed)
                    if self.ASRMode == "ali":
                        self.__aLiNls.send(processed.tobytes())
                    else:
                        concatenated_audio.extend(processed.tobytes())

            except Exception as e:
                util.printInfo(1, self.username, "录音失败: " + str(e))

    # 异步发送 WebSocket 通知
    def __notify_listening_status(self):
        current_time = time.time()
        if current_time - self.__last_ws_notify_time < self.__ws_notify_interval:
            return

        def send_ws_notification():
            try:
                if wsa_server.get_web_instance().is_connected(self.username):
                    wsa_server.get_web_instance().add_cmd({
                        "panelMsg": "聆听中...",
                        'Username': self.username,
                        'robot': f'{cfg.fay_url}/robot/Listening.jpg'
                    })
                if wsa_server.get_instance().is_connected(self.username):
                    content = {
                        'Topic': 'human',
                        'Data': {'Key': 'log', 'Value': "聆听中..."},
                        'Username': self.username,
                        'robot': f'{cfg.fay_url}/robot/Listening.jpg'
                    }
                    wsa_server.get_instance().add_cmd(content)
            except Exception as e:
                util.log(1, f"发送 WebSocket 通知失败: {e}")

        # 如果之前的通知线程还在运行，就不启动新的
        if self.__ws_notify_thread is None or not self.__ws_notify_thread.is_alive():
            self.__ws_notify_thread = threading.Thread(target=send_ws_notification)
            self.__ws_notify_thread.daemon = True
            self.__ws_notify_thread.start()
            self.__last_ws_notify_time = current_time

    def __save_audio_to_wav(self, data, sample_rate, filename):
        # 确保数据类型为 int16
        if data.dtype != np.int16:
            data = data.astype(np.int16)

        # 打开 WAV 文件
        with wave.open(filename, 'wb') as wf:
            n_channels = 1
            sampwidth = 2  # 16 位音频，每个采样点 2 字节
            wf.setnchannels(n_channels)
            wf.setsampwidth(sampwidth)
            wf.setframerate(sample_rate)
            wf.writeframes(data.tobytes())

    def __concatenate_audio_data(self, audio_data_list):
        # 将累积的音频数据块连接起来
        if not audio_data_list:
            return np.array([], dtype=np.int16)
        data = np.concatenate(audio_data_list)
        return data

    # 转变为单声道 np.int16
    def __process_audio_data(self, data, channels):
        data = bytearray(data)
        data = np.frombuffer(data, dtype=np.int16)
        data = np.reshape(data, (-1, channels))
        mono_data = np.mean(data, axis=1).astype(np.int16)
        return mono_data

    def set_processing(self, processing):
        self.__processing = processing

    def start(self):
        MyThread(target=self.__record).start()

    def stop(self):
        self.__running = False

    @abstractmethod
    def on_speaking(self, text):
        """
        子类实现：当识别到用户“唤醒后”的语音内容时，会回调到这里
        """
        pass

    @abstractmethod
    def get_stream(self):
        """
        子类实现：返回一个阻塞式的音频流对象（例如 PyAudio stream）
        """
        pass

    @abstractmethod
    def is_remote(self):
        """
        子类实现：如果是远程音频输入，则返回 True；本地麦克风返回 False
        """
        pass
