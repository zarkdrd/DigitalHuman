from pathlib import Path
import audioop
import math
import time
import threading
import webrtcvad
from abc import abstractmethod
from queue import Queue
from collections import deque
from asr.ali_nls import ALiNls
from asr.funasr import FunASR
from core import wsa_server
from scheduler.thread_manager import MyThread
from myutils import util
from myutils import config_util as cfg
import numpy as np
import tempfile
import wave
import os  # 用于路径处理
from core import fay_core
from core import interact
from myutils import config_util, util
from fei_manager import get_feifei_instance
from core.fay_core import auto_play_lock
from sendcommand import send_command
# 新增：导入 speechbrain 用于声纹识别（已更新到 v1.0+ 兼容导入）
from speechbrain.inference import SpeakerRecognition

# 新增：用于内存加载与重采样
import torch
import torchaudio

# 加载配置
config_util.load_config()
_ATTACK = float(config_util.voice_attack)
_RELEASE = float(config_util.voice_release)
_WAKEUP_TIMEOUT = int(config_util.voice_wakeuptime)
_BLOCK_AFTER_SPEAK_START = float(config_util.voice_aftertime)
_WAKEWORDS = int(config_util.wakewords)

class Recorder:
    def __init__(self, fay_instance):
        self.__fay = get_feifei_instance()
        self.__running = True
        self.__processing = False
        self.__history_level = []
        self.__history_data = [] # 保存原始帧 bytes，作为 prebuffer
        self.__dynamic_threshold = float(config_util.voice_dynamicthreshold)
        self.noise_floor = 200.0
        # 使用最激进的 VAD 模式（3），在强噪环境更严格
        self.vad = webrtcvad.Vad(3)
        self.__MAX_LEVEL = 25000
        try:
            self.__min_volume_threshold = float(config_util.voice_minvolumethreshold)
        except Exception:
            self.__min_volume_threshold = 0.1
        # 高通滤波器参数（提高到 220 Hz）
        self._hp_fc = 250.0
        self._hp_last_x = 0.0
        self._hp_last_y = 0.0
        # FFT、平滑与 EMA
        self._fft_len = 2048
        self._rms_history = deque(maxlen=8)
        self._band_ratio_ema = 0.0
        self._band_ratio_alpha = 0.3
        # 两阶段监控参数（可调）
        self.monitor_frame_required = 3 # 连续多少帧认为有“证据”
        self.prebuffer_frames = 10 # 激活后回送多少历史帧
        self.monitor_cooldown = 3 # 假阳性冷却
        # 收紧低频阈值（更严格判风噪）
        self.low_freq_ratio_threshold = 0.4
        self.band_ratio_vad_threshold = 0.20
        # 关闭强行通过后门：不再使用 band_ratio_force_threshold
        # 新增：谱平坦度阈值，用于检测“嘶嘶”的风噪
        # 值越高，越接近噪音。人声通常 < 0.1
        self.spectral_flatness_threshold = 0.2
        self._sfm_noise_count = 0
        self._sfm_noise_required = 4 # 需要连续多少帧 SFM 高才认定为噪声
        self.monitor_count = 0
        self.last_false_time = 0.0
        self.ASRMode = cfg.ASR_mode
        self.__aLiNls = None
        self.is_awake = False
        self.wakeup_matched = False
        if cfg.config['source']['wake_word_enabled']:
            self.timer = threading.Timer(_WAKEUP_TIMEOUT, self.reset_wakeup_status)
        self.username = 'User'
        self.channels = 2  # 麦克风是2通道
        self.sample_rate = 16000
        self.is_reading = False
        self.stream = None
        self.__last_ws_notify_time = 0
        self.__ws_notify_interval = 0.5
        self.__ws_notify_thread = None
        self.__fay_speaking_start_time = 0
        # 声纹相关
        self.target_speaker_emb = None
        self.cosine_similarity_threshold = 0.5  # 修改：阈值

        # SpeechBrain 预训练模型
        self.verification = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-resnet-voxceleb",
            savedir="pretrained_models/spkrec-resnet-voxceleb"
        )

        # cache dir
        self.cache_dir = str((Path.cwd() / "cache_data").resolve())
        os.makedirs(self.cache_dir, exist_ok=True)

    def _embed_from_file(self, filepath: str):
        """
        解决双声道 + 短语音 + 音量不一致导致相似度暴跌的问题
        """
        try:
            if not os.path.exists(filepath):
                util.printInfo(1, self.username, f"_embed_from_file: 文件不存在: {filepath}")
                return None
            wav, sr = torchaudio.load(filepath)  # [channels, time]
        except:
            return None

        # 关键1：如果麦克风是双声道，必须先转单声道（非常重要！！！）
        if wav.size(0) > 1:
            # 左右声道做能量归一化后再平均（防止左右声道能量差太大）
            left = wav[0]
            right = wav[1]
            left_energy = (left ** 2).mean()
            right_energy = (right ** 2).mean()
            if right_energy > 0:
                scale = left_energy / right_energy
                right = right * scale
            wav = (left + right) / 2
            wav = wav.unsqueeze(0)  # 变回 [1, time]

        # 关键2. 去直流
        wav = wav - wav.mean()

        # 3. 强制音量归一化到 -20dBFS（最关键）
        rms = wav.abs().mean()
        if rms > 0:
            target = 10 ** (-20 / 20)   # -20dBFS
            wav = wav * (target / rms)

        # 4. 重采样到 16000
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)

        # 5. 短语音自动重复拼接成长度（<3秒的重复到6秒）
        samples = wav.size(1)
        min_samples = 16000 * 3   # 至少3秒
        target_samples = 16000 * 6  # 目标6秒（模型最舒服长度）

        if samples < min_samples:
            # 重复拼接自己直到够长
            repeat = (target_samples + samples - 1) // samples
            wav = wav.repeat(1, repeat)
        
        # 6. 截取或补零到 6 秒
        if wav.size(1) > target_samples:
            start = (wav.size(1) - target_samples) // 2
            wav = wav[:, start:start + target_samples]
        else:
            pad = target_samples - wav.size(1)
            wav = torch.nn.functional.pad(wav, (pad//2, pad - pad//2))

        # 7. 最后一步：encode_batch 必须加 normalize=True
        with torch.no_grad():
            emb = self.verification.encode_batch(wav, normalize=True)
        return emb

    def _ensure_emb_tensor(self, emb):
        """
        确保 embedding 是 torch.Tensor 且为 2D（[batch, dim]）。
        支持传入 list/np/torch。
        """
        if emb is None:
            return None
        # 如果是 list（比如 list of numpy），尝试转 tensor
        if isinstance(emb, list):
            try:
                emb = torch.stack([torch.as_tensor(e) if not isinstance(e, torch.Tensor) else e for e in emb], dim=0)
            except Exception:
                try:
                    emb = torch.as_tensor(np.array(emb))
                except Exception:
                    return None
        elif isinstance(emb, np.ndarray):
            emb = torch.as_tensor(emb)
        elif not isinstance(emb, torch.Tensor):
            try:
                emb = torch.as_tensor(emb)
            except Exception:
                return None

        # 现在 emb 是 tensor
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)
        elif emb.dim() > 2:
            # 把多维展平为 (batch, dim)
            b = emb.size(0)
            emb = emb.view(b, -1)
        return emb

    def asrclient(self):
        if self.ASRMode == "ali":
            return ALiNls(self.username)
        elif self.ASRMode in ("funasr", "sensevoice"):
            return FunASR(self.username)
        return None

    def save_buffer_to_file(self, buffer) -> str:
        """
        安全保存音频到临时wav（彻底解决 Windows 双路径 + System error 问题）
        """
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # 手动生成不重复的文件名
        timestamp = int(time.time() * 1000)
        rand_num = np.random.randint(10000, 99999)
        filename = f"vp_{timestamp}_{rand_num}.wav"
        abs_path = os.path.join(self.cache_dir, filename)
        abs_path = os.path.normpath(abs_path)  # 标准化路径（Windows 用 \）

        try:
            with wave.open(abs_path, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                wf.writeframes(buffer)
            util.printInfo(1, self.username, f"临时音频保存成功 → {abs_path}")
            return abs_path
        except Exception as e:
            util.printInfo(1, self.username, f"保存临时音频失败: {e}")
            raise

    def cleanup_old_temp_files(self):
        """清理 cache_data 里超过 10分钟的临时声纹临时文件"""
        if not os.path.exists(self.cache_dir):
            return
        now = time.time()
        for f in os.listdir(self.cache_dir):
            if f.startswith("vp_") and f.endswith(".wav"):
                fp = os.path.join(self.cache_dir, f)
                if os.path.getctime(fp) < now - 600:  # 10分钟前
                    try:
                        os.remove(fp)
                    except:
                        pass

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
        self.wakeup_matched = False
        self.target_speaker_emb = None  # 新增：重置声纹锁定
        with auto_play_lock:
            self.__fay.can_auto_play = True
        util.printInfo(1, self.username, "[Recorder] 30秒无语音，重置为待唤醒模式")
        self.cleanup_old_temp_files()

    def __is_human_frame(self, frame_bytes):
        """
        判断单帧（10/20/30ms bytes）是否为人声证据帧。
        重要：frame_bytes 必须是 **滤波后的** bytes（HPF 后）。
        返回 (is_human, band_ratio, low_freq_ratio)
        """
        if not frame_bytes:
            return False, 0.0, 0.0
        valid_lengths = [int(self.sample_rate * 2 * t / 1000) for t in (10, 20, 30)]
        if len(frame_bytes) not in valid_lengths:
            return False, 0.0, 0.0
        try:
            data = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32)
        except Exception:
            return False, 0.0, 0.0
        if data.size == 0:
            return False, 0.0, 0.0
        fftlen = self._fft_len
        if data.size < fftlen:
            padded = np.zeros(fftlen, dtype=np.float32)
            padded[:data.size] = data
        else:
            padded = data[:fftlen]
        S = np.abs(np.fft.rfft(padded))
        freqs = np.fft.rfftfreq(fftlen, 1.0 / self.sample_rate)
        total_energy = np.sum(S) + 1e-9
        low_idx = np.where(freqs < 300)[0]
        low_energy = np.sum(S[low_idx]) if low_idx.size > 0 else 0.0
        low_freq_ratio = low_energy / total_energy
        band_idx = np.where((freqs >= 300) & (freqs <= 3400))[0]
        band_energy = np.sum(S[band_idx]) if band_idx.size > 0 else 0.0
        band_ratio = band_energy / total_energy
        # EMA 平滑 band_ratio
        self._band_ratio_ema = (self._band_ratio_alpha * band_ratio +
                                (1 - self._band_ratio_alpha) * self._band_ratio_ema)
        smooth_band = self._band_ratio_ema
               
        # ===================================================
        # 如果低频占比太高，判定为噪声（风）
        if low_freq_ratio > self.low_freq_ratio_threshold:
            return False, smooth_band, low_freq_ratio
        # 若 band_ratio 太小，也判非人声
        if smooth_band < self.band_ratio_vad_threshold:
            return False, smooth_band, low_freq_ratio
        # 优先用 VAD 判断（此处传入的是 **已滤波** 的 frame_bytes）
        try:
            is_speech = self.vad.is_speech(frame_bytes, self.sample_rate)
        except Exception:
            is_speech = False
        if not is_speech:
            # VAD 都说不是人声，直接拒绝
            return False, smooth_band, low_freq_ratio
        # SFM 判断：若谱平坦度过高（近似白噪声），视为噪声
        try:
            # 使用功率谱（更稳定）
            P = S ** 2
            # 使用语音带（300-3400Hz）做 SFM 计算更有针对性
            band_idx = np.where((freqs >= 300) & (freqs <= 3400))[0]
            if band_idx.size > 0:
                band_P = P[band_idx]
            else:
                band_P = P
            # 过滤掉近零值，避免 log(0)
            band_P_pos = band_P[band_P > 1e-12]
            if band_P_pos.size > 0:
                geom_mean = np.exp(np.mean(np.log(band_P_pos)))
                arith_mean = np.mean(band_P_pos)
                sfm = geom_mean / (arith_mean + 1e-12)
            else:
                sfm = 0.0
        except Exception:
            sfm = 0.0
        # debug: 在调参阶段打印 sfm 值（可注释掉）
        # util.printInfo(1, self.username, f"DEBUG SFM={sfm:.4f}, band_ratio={smooth_band:.3f}, low_ratio={low_freq_ratio:.3f}")
        # 如果 SFM 很高，认为本帧可能是“平坦的噪声（hiss）”
        if sfm > self.spectral_flatness_threshold:
            # 连续计数：只有连续 N 帧都高，才视为确定噪声
            self._sfm_noise_count += 1
            if self._sfm_noise_count >= self._sfm_noise_required:
                # 达到连续阈值，判定为噪声并清零计数
                self._sfm_noise_count = 0
                # 可选：记录冷却时间，避免反复触发（由外层 monitor_cooldown 控制）
                return False, smooth_band, low_freq_ratio
            else:
                # 尚未达到连续阈值，暂时不当作强证据（返回 False 让 monitor_count 清零）
                return False, smooth_band, low_freq_ratio
        else:
            # 本帧 SFM 正常，重置计数
            self._sfm_noise_count = 0
        # ===================================================
        # 恭喜：通过了所有检查，这帧是人声
        return True, smooth_band, low_freq_ratio
   
    def __waitingResult(self, iat, audio_data):
        """异步提交 ASR 并处理结果；finally 中保证 __processing 被清理"""
        self.__processing = True
        start_time = time.time()
        tm = time.time()
        try:
            if isinstance(audio_data, np.ndarray):
                raw_bytes = audio_data.tobytes()
            else:
                raw_bytes = audio_data
            if self.ASRMode in ("funasr", "sensevoice"):
                file_url = self.save_buffer_to_file(raw_bytes)
                try:
                    iat.send_url(file_url)
                except Exception:
                    pass
            while not getattr(iat, "done", True) and time.time() - start_time < 1.5:
                time.sleep(0.01)
            text = getattr(iat, "finalResults", "")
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
                                try:
                                    wakeup_wav_path = self.save_buffer_to_file(raw_bytes)
                                    util.printInfo(1, self.username, f"生成临时WAV路径: {wakeup_wav_path}")

                                    # ========== 推荐稳妥：直接从文件生成 embedding ==========
                                    emb = self._embed_from_file(wakeup_wav_path)
                                    if emb is not None:
                                        # 存下 embedding（统一为 2D tensor）
                                        self.target_speaker_emb = self._ensure_emb_tensor(emb)
                                        util.printInfo(1, self.username, "声纹已锁定，只听你的声音！")
                                    else:
                                        util.printInfo(1, self.username, "声纹提取失败（跳过锁定）")
                                        self.target_speaker_emb = None
                                except Exception as e:
                                    util.printInfo(1, self.username, f"声纹提取失败（跳过锁定）: {e}")
                                    self.target_speaker_emb = None

                                # 唤醒成功后其它逻辑（发送 websocket, start timer...）保持不变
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
                                send_command("textshow", ["正在聆听中..."," 您请讲 "], 1)
                                # 此时不再进行本轮语音的 on_speaking；直接 return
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
                                return
                        # 如果已经唤醒了，就把这句话当成“用户唤醒后的问题”来处理
                        else:
                            # 已唤醒 -> 这是用户的实际问题，需要做声纹验证（若锁定了声纹）
                            if self.target_speaker_emb is not None:
                                try:
                                    current_wav_path = self.save_buffer_to_file(raw_bytes)
                                    util.printInfo(1, self.username, f"当前验证路径: {current_wav_path}")
                                    if not os.path.exists(current_wav_path):
                                        raise FileNotFoundError(f"当前文件不存在: {current_wav_path}")

                                    # ========== 生成当前 utterance 的 embedding ==========
                                    current_emb = self._embed_from_file(current_wav_path)
                                    if current_emb is None:
                                        raise Exception("当前音频生成 embedding 失败")

                                    # 修改3：替换为直接torch.cosine_similarity
                                    emb1 = self._ensure_emb_tensor(self.target_speaker_emb)
                                    emb2 = self._ensure_emb_tensor(current_emb)
                                    if emb1 is None or emb2 is None:
                                        raise Exception("embedding 格式错误")

                                    score = torch.cosine_similarity(emb1, emb2, dim=1).item()

                                    util.printInfo(1, self.username, f"【声纹相似度】{score:.3f}")

                                    if score < self.cosine_similarity_threshold:
                                        util.printInfo(1, self.username, "声纹不匹配，拒绝路人指令")
                                        return
                                    else:
                                        # 修改4：添加滑动平均更新
                                        new_emb = 0.7 * emb1 + 0.3 * emb2
                                        self.target_speaker_emb = new_emb / new_emb.norm(dim=1, keepdim=True)
                                except Exception as e:
                                    util.printInfo(1, self.username, f"声纹验证失败（本次放行）: {e}")
                                    # 可选：验证失败时仍然继续（避免误拒）
                            # 通过验证或未锁定声纹 -> 处理 on_speaking
                            try:
                                self.timer.cancel()
                            except Exception:
                                pass
                            # 先把本次用户提问交给 on_speaking
                            self.on_speaking(text)
                            # send_command("textshow", [" 请稍等 ","我正在思考..."], 1)
                            # 处理完用户提问后，重新启动 30 秒超时计时
                            self.timer = threading.Timer(_WAKEUP_TIMEOUT, self.reset_wakeup_status)
                            self.timer.start()
                            # 记录机器人播音刚开始的时刻，触发 __record 中短暂屏蔽
                            self.__fay_speaking_start_time = time.time()
                            return

                    # ========== 前置唤醒模式 ==========
                    elif cfg.config['source']['wake_word_type'] == 'front':
                        # （逻辑基本同上：检测到前置唤醒词后，使用 _embed_from_file 锁定声纹并后续验证）
                        wake_word = cfg.config['source']['wake_word']
                        wake_word_list = wake_word.split(',')
                        wake_up = False
                        wake_up_word = ""
                        max_prefix_len = _WAKEWORDS # 在前20个字内检测唤醒词
                        for word in wake_word_list:
                            idx = text.find(word)
                            # 检查唤醒词是否出现在前20个字符内
                            if idx != -1 and idx <= max_prefix_len:
                                wake_up_word = word
                                wake_up = True
                                break
                        if wake_up:
                            try:
                                wakeup_wav_path = self.save_buffer_to_file(raw_bytes)
                                util.printInfo(1, self.username, f"前置生成临时WAV路径: {wakeup_wav_path}")
                                if not os.path.exists(wakeup_wav_path):
                                    raise FileNotFoundError(f"前置文件不存在: {wakeup_wav_path}")

                                emb = self._embed_from_file(wakeup_wav_path)
                                if emb is not None:
                                    self.target_speaker_emb = self._ensure_emb_tensor(emb)
                                    util.printInfo(1, self.username, "声纹已锁定，只听你的声音！")
                                else:
                                    util.printInfo(1, self.username, "前置声纹提取失败（跳过锁定）")
                                    self.target_speaker_emb = None
                            except Exception as e:
                                util.printInfo(1, self.username, f"前置声纹提取失败（跳过锁定）: {e}")
                                self.target_speaker_emb = None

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

                            # 后续 current 音频验证（如果 target target_speaker_emb 非空）
                            if self.target_speaker_emb is not None:
                                try:
                                    current_wav_path = self.save_buffer_to_file(raw_bytes)
                                    util.printInfo(1, self.username, f"前置验证路径: {current_wav_path}")
                                    if not os.path.exists(current_wav_path):
                                        raise FileNotFoundError(f"前置验证文件不存在: {current_wav_path}")
                                    current_emb = self._embed_from_file(current_wav_path)
                                    if current_emb is None:
                                        raise Exception("前置验证 embedding 失败")
                                    emb1 = self._ensure_emb_tensor(self.target_speaker_emb)
                                    emb2 = self._ensure_emb_tensor(current_emb)
                                    with torch.no_grad():
                                        score_tensor = self.verification.similarity(emb1, emb2)
                                    score = float(score_tensor.item()) if isinstance(score_tensor, torch.Tensor) and score_tensor.numel() == 1 else float(score_tensor[0])
                                    prediction = bool(score >= self.cosine_similarity_threshold)
                                    if not prediction:
                                        util.printInfo(1, self.username, f"声纹不匹配，拒绝路人指令（相似度{score:.3f}）")
                                        return
                                except Exception as e:
                                    util.printInfo(1, self.username, f"前置声纹验证失败（跳过，接受指令）: {e}")

                            self.on_speaking(question)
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
                            return
                # ========== 非唤醒模式（直接识别） ==========
                self.on_speaking(text)
            else:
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
        finally:
            self.__processing = False

    # __record 方法和其余功能保持不变（为保持完整性，这里继续保留原本流程）
    def __record(self):
        try:
            stream = self.get_stream()
        except Exception as e:
            util.printInfo(1, self.username, f"录音设备出错: {e}")
            return
        frame_ms = 20
        bytes_per_frame = int(self.sample_rate * 2 * (frame_ms / 1000.0))
        read_chunk = bytes_per_frame
        frame_buffer = bytearray()
        isSpeaking = False
        last_mute_time = time.time()
        last_speaking_time = time.time()
        audio_data_list = []
        concatenated_audio = bytearray()
        while self.__running:
            try:
                cfg.load_config()
                record_cfg = cfg.config['source']['record']
                if not record_cfg['enabled'] and not self.is_remote():
                    time.sleep(1)
                    continue
                self.is_reading = True
                data = stream.read(read_chunk, exception_on_overflow=False)
                self.is_reading = False
            except Exception as e:
                data = None
                util.log(1, f"请检查录音设备是否有误，再重新启动! {e}")
                self.__running = False
            if not data:
                time.sleep(0.001)
                continue
            # 屏蔽 fay 播音开始小窗口
            if self.__fay.speaking and (time.time() - self.__fay_speaking_start_time) < _BLOCK_AFTER_SPEAK_START:
                continue
            if self.__fay.speaking and cfg.config['source']['wake_word_type'] == 'front' and self.wakeup_matched:
                continue
            frame_buffer.extend(data)
            while len(frame_buffer) >= bytes_per_frame:
                frame_bytes = bytes(frame_buffer[:bytes_per_frame])
                del frame_buffer[:bytes_per_frame]
                # 保存历史原始帧
                if len(self.__history_data) >= 50:
                    self.__history_data.pop(0)
                self.__history_data.append(frame_bytes)
                # 转为 int16 单声道
                try:
                    raw = np.frombuffer(frame_bytes, dtype=np.int16)
                except Exception:
                    raw = np.array([], dtype=np.int16)
                if raw.size == 0:
                    continue
                if self.channels > 1:
                    try:
                        raw = raw.reshape(-1, self.channels)
                        raw = np.mean(raw, axis=1).astype(np.int16)
                    except Exception:
                        raw = raw[:, 0]
                # 一阶高通滤波（HPF），状态保留
                x = raw.astype(np.float32)
                dt = 1.0 / self.sample_rate
                rc = 1.0 / (2.0 * math.pi * self._hp_fc)
                alpha = rc / (rc + dt)
                x_prev = self._hp_last_x
                y_prev = self._hp_last_y
                y = np.empty_like(x)
                for i, xi in enumerate(x):
                    yi = alpha * (y_prev + xi - x_prev)
                    y[i] = yi
                    x_prev = xi
                    y_prev = yi
                self._hp_last_x = float(x_prev)
                self._hp_last_y = float(y_prev)
                filtered = np.clip(y, -32768, 32767).astype(np.int16)
                # **关键：用于判定的 bytes（已滤波）**
                filtered_bytes = filtered.tobytes()
                # 平滑 RMS（基于滤波后信号）
                level = math.sqrt(float(np.mean(filtered.astype(np.float32) ** 2)))
                self._rms_history.append(level)
                smooth_level = float(np.median(np.array(self._rms_history)))
                if len(self.__history_level) >= 500:
                    self.__history_level.pop(0)
                self.__history_level.append(smooth_level)
                percentage = smooth_level / self.__MAX_LEVEL
                history_percentage = self.__get_history_percentage(30)
                if history_percentage > self.__dynamic_threshold:
                    self.__dynamic_threshold += (history_percentage - self.__dynamic_threshold) * 0.0025
                else:
                    self.__dynamic_threshold += (history_percentage - self.__dynamic_threshold) * 1
                # 静默快速过滤
                if not isSpeaking and percentage < self.__min_volume_threshold:
                    last_mute_time = time.time()
                    self.monitor_count = 0
                    continue
                # ----- 两阶段监控逻辑 -----
                if not isSpeaking:
                    if time.time() - self.last_false_time < self.monitor_cooldown:
                        continue
                    is_human, band_ratio, low_freq_ratio = self.__is_human_frame(filtered_bytes)
                    # 若低频占比较高，判风噪并冷却
                    if low_freq_ratio > self.low_freq_ratio_threshold:
                        self.monitor_count = 0
                        self.last_false_time = time.time()
                        continue
                    # **evidence 仅依赖 is_human（关闭 band_ratio 后门）**
                    evidence = bool(is_human)
                    if evidence:
                        self.monitor_count += 1
                    else:
                        self.monitor_count = 0
                    if self.monitor_count >= self.monitor_frame_required and not self.__processing:
                        # 进入 active（录音）状态
                        isSpeaking = True
                        util.printInfo(1, self.username, "监控确认有人声，进入录音（active）状态...")
                        self.__notify_listening_status()
                        self.__aLiNls = self.asrclient()
                        try:
                            self.__aLiNls.start()
                        except Exception:
                            pass
                        # 回送 prebuffer（使用原始历史帧，以保证 ASR 收到原始音）
                        prebuf = self.__history_data[-self.prebuffer_frames:] if len(self.__history_data) > 0 else []
                        for buf in prebuf:
                            processed = self.__process_audio_data(buf, self.channels)
                            audio_data_list.append(processed)
                            if self.ASRMode == "ali":
                                try:
                                    self.__aLiNls.send(processed.tobytes())
                                except Exception:
                                    pass
                            else:
                                concatenated_audio.extend(processed.tobytes())
                        self.monitor_count = 0
                    else:
                        continue
                # active 状态：把原始帧（非滤波）送给 ASR（保留原始音质供识别）
                if isSpeaking:
                    processed = self.__process_audio_data(frame_bytes, self.channels)
                    audio_data_list.append(processed)
                    if self.ASRMode == "ali":
                        try:
                            self.__aLiNls.send(processed.tobytes())
                        except Exception:
                            pass
                    else:
                        concatenated_audio.extend(processed.tobytes())
                    # 结束判定：连续静音则结束 active
                    if percentage < self.__min_volume_threshold:
                        if time.time() - last_speaking_time > _RELEASE:
                            isSpeaking = False
                            try:
                                self.__aLiNls.end()
                            except Exception:
                                pass
                            util.printInfo(1, self.username, "active 结束，提交识别（异步）...")
                            mono_data = self.__concatenate_audio_data(audio_data_list)
                            threading.Thread(target=self.__waitingResult, args=(self.__aLiNls, mono_data), daemon=True).start()
                            try:
                                self.__save_audio_to_wav(mono_data, self.sample_rate, "cache_data/input.wav")
                            except Exception:
                                pass
                            audio_data_list = []
                            self.last_false_time = time.time()
                        else:
                            pass
                    else:
                        last_speaking_time = time.time()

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
        if self.__ws_notify_thread is None or not self.__ws_notify_thread.is_alive():
            self.__ws_notify_thread = threading.Thread(target=send_ws_notification, daemon=True)
            self.__ws_notify_thread.start()
            self.__last_ws_notify_time = current_time

    def __save_audio_to_wav(self, data, sample_rate, filename):
        if isinstance(data, np.ndarray):
            arr = data
        else:
            try:
                arr = np.frombuffer(data, dtype=np.int16)
            except Exception:
                arr = np.array([], dtype=np.int16)
        if arr.dtype != np.int16:
            arr = arr.astype(np.int16)
        with wave.open(filename, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(arr.tobytes())

    def __concatenate_audio_data(self, audio_data_list):
        if not audio_data_list:
            return np.array([], dtype=np.int16)
        return np.concatenate(audio_data_list)

    def __process_audio_data(self, data, channels):
        if isinstance(data, bytes):
            arr = np.frombuffer(data, dtype=np.int16)
        elif isinstance(data, np.ndarray):
            arr = data
        else:
            try:
                arr = np.frombuffer(bytes(data), dtype=np.int16)
            except Exception:
                return np.array([], dtype=np.int16)
        if channels > 1:
            try:
                arr = arr.reshape(-1, channels)
                mono = np.mean(arr, axis=1).astype(np.int16)
            except Exception:
                mono = arr.astype(np.int16)
        else:
            mono = arr.astype(np.int16)
        return mono

    def set_processing(self, processing):
        self.__processing = processing

    def start(self):
        MyThread(target=self.__record).start()

    def stop(self):
        self.__running = False

    @abstractmethod
    def on_speaking(self, text):
        pass

    @abstractmethod
    def get_stream(self):
        pass

    @abstractmethod
    def is_remote(self):
        pass