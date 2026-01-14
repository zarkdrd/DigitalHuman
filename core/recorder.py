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

# 新增：导入 speechbrain 用于声纹识别
from speechbrain.inference import SpeakerRecognition

# 新增：用于内存加载与重采样
import torch
import torchaudio
import torch.nn.functional as F

# 加载配置
config_util.load_config()
_ATTACK = float(config_util.voice_attack)
_RELEASE = float(config_util.voice_release)
_WAKEUP_TIMEOUT = int(config_util.voice_wakeuptime)
# 这个参数现在建议作为“播报结束后额外等待的时间”，防止尾音回声
_BLOCK_AFTER_SPEAK_START = float(config_util.voice_aftertime) 
_WAKEWORDS = int(config_util.wakewords)
_VOICEPRINT = float(config_util.voiceprint)
# _CARDOUT = cfg.cardout
class Recorder:
    def __init__(self, fay_instance):
        self.__fay = get_feifei_instance()
        self.__running = True
        self.__processing = False
        self.__history_level = []
        self.__history_data = [] # 保存原始帧 bytes，作为 prebuffer
        self.__dynamic_threshold = float(config_util.voice_dynamicthreshold)
        self.noise_floor = 200.0
        
        self.special_funcs = {}
        try:
                    # 动态读取 [SpecialFunc] 下的所有配置项
                    if cfg.system_config.has_section('SpecialFunc'):
                        items = cfg.system_config.items('SpecialFunc')
                        for cmd_name, value in items:
                            if ';' in value:
                                # 分割 触发词字符串 和 回复语
                                phrases_part, reply_text = value.split(';', 1)
                                # 去掉回复语的双引号
                                reply_text = reply_text.strip().strip('"')
                                # 分割多个触发词
                                phrases = [p.strip() for p in phrases_part.split(',') if p.strip()]
                                
                                for p in phrases:
                                    # 存储：每个触发词映射到 指令和回复语
                                    self.special_funcs[p] = {
                                        "cmd": cmd_name.strip(),
                                        "reply": reply_text
                                    }
                        util.printInfo(1, self.username, f"成功加载 {len(items)} 组特殊功能指令")
        except Exception as e:
            util.printInfo(1, self.username, f"解析 SpecialFunc 复杂的配置失败: {e}")
            self.special_funcs = {}
            
        # 调整 VAD 模式为 2（中等激进），平衡敏感度和噪声抑制
        self.vad = webrtcvad.Vad(2)
        self.__MAX_LEVEL = 25000
        try:
            self.__min_volume_threshold = float(config_util.voice_minvolumethreshold)
        except Exception:
            self.__min_volume_threshold = 0.1
        # 高通滤波器参数（调整到 200 Hz 以更好地过滤低频噪声）
        self._hp_fc = 200.0
        self._hp_last_x = 0.0
        self._hp_last_y = 0.0
        # FFT、平滑与 EMA
        self._fft_len = 2048
        self._rms_history = deque(maxlen=8)
        self._band_ratio_ema = 0.0
        self._band_ratio_alpha = 0.3
        # 两阶段监控参数（放宽激活要求，提高对人声的敏感度）
        self.monitor_frame_required = 2 # 连续多少帧认为有“证据”（减少到2，提高触发率）
        self.prebuffer_frames = 10 # 激活后回送多少历史帧
        self.monitor_cooldown = 3 # 假阳性冷却
        # 放宽低频阈值（从0.4到0.45，减少对人声的误拒）
        self.low_freq_ratio_threshold = 0.45
        self.band_ratio_vad_threshold = 0.20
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
        # 这个时间戳现在用于记录“上一次播报结束的时间”
        self.__last_fay_speak_end_time = 0
        # 声纹相关
        self.target_speaker_emb = None
        # 声纹识别的阈值，调整为 0.20
        self.cosine_similarity_threshold = _VOICEPRINT

        # cache dir
        self.cache_dir = str((Path.cwd() / "cache_data").resolve())
        os.makedirs(self.cache_dir, exist_ok=True)

        # ---------------------------------------------------------------------
        # 修改：声纹识别模型加载 (切换为 ECAPA-TDNN，支持离线)
        # ---------------------------------------------------------------------
        # 强制指定本地模型保存路径
        self.model_dir = str((Path.cwd() / "pretrained_models" / "spkrec-ecapa-voxceleb").resolve())
        os.makedirs(self.model_dir, exist_ok=True)
        
        # 检查本地是否有关键文件，如果有则认为已下载
        # 注意：ECAPA模型关键文件通常是 embedding_model.ckpt 和 hyperparams.yaml
        is_local_exist = (Path(self.model_dir) / "hyperparams.yaml").exists()
        
        source_repo = "speechbrain/spkrec-ecapa-voxceleb" # 更好支持短语音的模型
        
        util.printInfo(1, self.username, f"正在加载声纹模型... (本地路径: {self.model_dir})")
        
        try:
            # 自动判断设备
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.verification = SpeakerRecognition.from_hparams(
                source=self.model_dir if is_local_exist else source_repo,
                savedir=self.model_dir,
                run_opts={"device": device}
            )
            util.printInfo(1, self.username, f"声纹模型加载成功! 设备: {device}")
        except Exception as e:
            util.printInfo(1, self.username, f"声纹模型加载失败: {e}")
            # 如果加载失败，为了防止程序崩溃，可能需要设置一个标志位或者由后续逻辑处理
            self.verification = None
            
    def handle_special_func(self, text: str) -> bool:
            for trigger_phrase, info in self.special_funcs.items():
                if trigger_phrase in text: 
                    cmd = info['cmd']
                    reply = info['reply']

                    # 1. 执行命令发送 (默认发送 0,0,0)
                    send_command(cmd, 0, 0, 0)

                    # 2. 执行交互回复
                    intt = interact.Interact("auto_play", 2, {'user': self.username, 'text': reply})
                    self.__fay.on_interact(intt)

                    util.printInfo(1, self.username, f"触发功能: {trigger_phrase} -> 执行 {cmd}")
                    return True
            return False
     
    def _embed_from_file(self, filepath: str):
        """
        修复版：解决 NaN、短语音拼接、声道处理
        """
        if self.verification is None:
            return None
            
        try:
            if not os.path.exists(filepath):
                util.printInfo(1, self.username, f"_embed_from_file: 文件不存在: {filepath}")
                return None
            wav, sr = torchaudio.load(filepath)  # [channels, time]
        except Exception as e:
            util.printInfo(1, self.username, f"读取音频失败: {e}")
            return None

        # 1. 强制转单声道
        if wav.size(0) > 1:
            # 简单平均即可，比能量加权更稳定，防止 nan
            wav = wav.mean(dim=0, keepdim=True)

        # 2. 去直流
        wav = wav - wav.mean()

        # 3. 能量检测 (防止静音导致 NaN)
        energy = (wav ** 2).mean()
        if energy < 1e-6:
            util.printInfo(1, self.username, "音频能量过低(静音)，跳过声纹提取")
            return None

        # 4. 强制音量归一化 (避免过大或过小)
        # 目标 -20dBFS
        rms = torch.sqrt(energy)
        if rms > 0:
            target = 10 ** (-20 / 20)
            wav = wav * (target / rms)

        # 5. 重采样到 16000
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)

        # 6. 短语音循环拼接策略 (针对两字唤醒词的关键优化)
        # ECAPA-TDNN 建议至少 2-3秒音频
        samples = wav.size(1)
        target_samples = 16000 * 3  # 凑够3秒

        if samples < target_samples:
            if samples < 160: # 0.01秒都不到，直接丢弃
                 return None
            repeat = (target_samples // samples) + 1
            wav = wav.repeat(1, repeat)
            # 截取到3秒左右，防止过长
            wav = wav[:, :target_samples]
        
        # 7. 提取 Embedding
        try:
            with torch.no_grad():
                # encode_batch 会输出 [batch, 1, emb_dim] 或 [batch, emb_dim]
                emb = self.verification.encode_batch(wav, normalize=True)
        except Exception as e:
            util.printInfo(1, self.username, f"模型推理异常: {e}")
            return None

        # 8. NaN 检查
        if torch.isnan(emb).any() or torch.isinf(emb).any():
            util.printInfo(1, self.username, "警告: 生成了无效的 embedding (NaN)")
            return None
            
        # 9. 额外的 L2 归一化 (带 epsilon 防止除零)
        emb = emb.squeeze() # 确保是 [dim] 或 [batch, dim]
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)
            
        norm = emb.norm(dim=1, keepdim=True)
        # 防止 norm 为 0
        emb = emb / (norm + 1e-6)
        
        return emb

    def _ensure_emb_tensor(self, emb):
        """
        确保 embedding 是 torch.Tensor 且为 2D（[batch, dim]）。
        """
        if emb is None:
            return None
        
        # 统一转 Tensor
        if not isinstance(emb, torch.Tensor):
            try:
                emb = torch.as_tensor(np.array(emb))
            except Exception:
                return None

        # 确保在正确的设备上
        if self.verification is not None:
            device = next(self.verification.mods.parameters()).device
            if emb.device != device:
                emb = emb.to(device)

        # 维度调整
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)
        elif emb.dim() > 2:
            b = emb.size(0)
            emb = emb.view(b, -1)
            
        # 归一化保障
        norm = emb.norm(dim=1, keepdim=True)
        emb = emb / (norm + 1e-6)
        
        return emb

    def asrclient(self):
        if self.ASRMode == "ali":
            return ALiNls(self.username)
        elif self.ASRMode in ("funasr", "sensevoice"):
            return FunASR(self.username)
        return None

    def save_buffer_to_file(self, buffer) -> str:
        """
        安全保存音频到临时wav
        """
        os.makedirs(self.cache_dir, exist_ok=True)
        
        timestamp = int(time.time() * 1000)
        rand_num = np.random.randint(10000, 99999)
        filename = f"vp_{timestamp}_{rand_num}.wav"
        abs_path = os.path.join(self.cache_dir, filename)
        abs_path = os.path.normpath(abs_path)

        try:
            with wave.open(abs_path, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                wf.writeframes(buffer)
            # util.printInfo(1, self.username, f"临时音频保存成功 → {abs_path}")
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
        self.target_speaker_emb = None  # 重置声纹锁定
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
        """异步提交 ASR 并处理结果"""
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
                if self.handle_special_func(text):
                    # 匹配到特殊功能，直接返回不进入 on_speaking
                    return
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
                                    # ========== 提取唤醒词声纹 ==========
                                    emb = self._embed_from_file(wakeup_wav_path)
                                    if emb is not None:
                                        self.target_speaker_emb = self._ensure_emb_tensor(emb)
                                        util.printInfo(1, self.username, "声纹已锁定(ECAPA-TDNN)，只听你的声音！")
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
                                # 触发机器人应答“在呢，你说？”
                                intt = interact.Interact("auto_play", 2, {'user': self.username, 'text': "在呢，你说？"})
                                self.__fay.on_interact(intt)
                                send_command("anim", 1, "在呢，您说", 50, 100)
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
                            # 已唤醒 -> 声纹验证逻辑
                            if self.target_speaker_emb is not None:
                                try:
                                    current_wav_path = self.save_buffer_to_file(raw_bytes)
                                    current_emb = self._embed_from_file(current_wav_path)
                                    
                                    if current_emb is None:
                                        # 如果因为音频太短或静音没提取到声纹，策略：放行但提示，或者稍微严厉点拒绝
                                        # 这里选择放行，避免误伤
                                        util.printInfo(1, self.username, "当前语音声纹特征不明显，跳过验证")
                                    else:
                                        emb1 = self._ensure_emb_tensor(self.target_speaker_emb)
                                        emb2 = self._ensure_emb_tensor(current_emb)
                                        
                                        # 使用 torch.cosine_similarity 并加入 epsilon
                                        score = torch.cosine_similarity(emb1, emb2, dim=1, eps=1e-6).item()
                                        
                                        if math.isnan(score):
                                            score = 0.0
                                            
                                        util.printInfo(1, self.username, f"【声纹相似度】{score:.3f}")

                                        if score < self.cosine_similarity_threshold:
                                            util.printInfo(1, self.username, "声纹不匹配，拒绝路人指令")
                                            return
                                        else:
                                            # 滑动平均更新 (比例可微调)
                                            new_emb = 0.75 * emb1 + 0.25 * emb2
                                            norm = new_emb.norm(dim=1, keepdim=True)
                                            self.target_speaker_emb = new_emb / (norm + 1e-6)
                                except Exception as e:
                                    util.printInfo(1, self.username, f"声纹验证异常（本次放行）: {e}")

                            try:
                                self.timer.cancel()
                            except Exception:
                                pass
                            # 判断是否为唤醒词加标点符号
                            wake_word = cfg.config['source']['wake_word']
                            wake_word_list = wake_word.split(',')
                            if any(word.strip() + '。' in text or word.strip() + '.' in text for word in wake_word_list):
                                util.printInfo(1, self.username, "检测到仅为唤醒词，重新让用户说话")
                                # 重新让用户说话，直接返回等待用户进一步输入
                                intt = interact.Interact("auto_play", 2, {'user': self.username, 'text': "请继续说话，您有什么问题？"})
                                self.__fay.on_interact(intt)
                                return

                            # 先把本次用户提问交给 on_speaking
                            self.on_speaking(text)
                            self.reset_wakeup_status() 
                            return

                    # ========== 前置唤醒模式 ==========
                    elif cfg.config['source']['wake_word_type'] == 'front':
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
                            
                            # 取出唤醒词后面的内容
                            idx = text.find(wake_up_word)
                            question = text[idx + len(wake_up_word):].lstrip()
                            self.__fay.sound_query = Queue()
                            time.sleep(0.3)

                            # 前置模式下，如果是同一句话，验证逻辑通常可以跳过（因为已经用这句话锁定了）
                            # 但为了保险，可以再次验证，或者只用 locked embedding 对比 question 部分
                            # 此处保持原逻辑：如果 target 存在，验证
                            if self.target_speaker_emb is not None:
                                # 注意：这里如果再次验证同一段音频，必然是高匹配
                                # 实际应用场景：这里应该是下一句话才验证。但保持原逻辑防止 bug
                                pass 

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

            # ================================================================
            # 修改：彻底屏蔽自问自答
            # 逻辑：如果 Fay 正在说话，直接清空所有缓存并跳过录音逻辑
            # ================================================================
            if self.__fay.speaking:
                # 记录说话结束时间，用于后续防尾音回声
                self.__last_fay_speak_end_time = time.time()
                # 说话时彻底清空缓存，防止积累数据
                frame_buffer.clear()
                self.__history_data.clear()
                self.__history_level.clear()
                self._rms_history.clear()
                self.monitor_count = 0
                isSpeaking = False # 强制重置录音状态
                # 稍微休眠，降低CPU占用
                time.sleep(0.05)
                continue
            
            # 防尾音回声：播报结束后额外等待一小段时间 (voice_aftertime)
            if time.time() - self.__last_fay_speak_end_time < _BLOCK_AFTER_SPEAK_START:
                 # 同样清空缓存，防止回声进入 VAD 判定
                 frame_buffer.clear()
                 self.__history_data.clear()
                 continue
            # ================================================================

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